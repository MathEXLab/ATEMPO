"""TENDE estimator (Section 4.3, Algorithms 1 and 2).

A single amortized score network learns all conditional/marginal score
functions of the future target Y needed for TE estimation. Depending on
``approach``:
  conditional: scores of p(Y | X, Z) (enc [1,0,0]) and p(Y | Z) (enc [1,-1,0])
  joint:       additionally the marginal score of p(Y) (enc [1,-1,-1])
and ``estimator``:
  1: TENDE-c  = Eq. (15) (conditional) / TENDE-j = Eq. (17) (joint)
  2: TENDEσ-c = Eq. (16) (conditional) / TENDEσ-j = Eq. (18) (joint),
     using the analytically known score -y/chi_t of the diffused Gaussian
     reference N(0, sigma^2 I).

Importance sampling over diffusion time (q(t) ∝ g_t^2 / var(t)) is used both
in training and at estimation time, following Appendix D and Franzese et al.
(2023).
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from .data import build_te_windows
from .network import ScoreNet
from .sde import VPSDE

ENC_COND_XZ = (1.0, 0.0, 0.0)    # score of p(Y | X, Z)
ENC_COND_Z = (1.0, -1.0, 0.0)    # score of p(Y | Z)
ENC_MARGINAL = (1.0, -1.0, -1.0) # score of p(Y)


class _EMA:
    """Exponential moving average of model parameters (momentum 0.999)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.lerp_(p, 1.0 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


class TENDE:
    """Transfer Entropy Neural Diffusion Estimator.

    Parameters largely follow Appendix D: VP-SDE with beta_min = 0.1,
    beta_max = 20, a single amortized U-Net-style MLP score network trained
    with Adam and EMA (0.999), z-score preprocessing, sigma = 1 for the
    Gaussian-reference variants.
    """

    def __init__(
        self,
        approach: str = "conditional",
        estimator: int = 1,
        sigma: float = 1.0,
        hidden: int | None = None,
        n_blocks: int = 2,
        time_dim: int = 128,
        lr: float = 1e-2,
        batch_size: int = 256,
        epochs: int = 300,
        ema_decay: float = 0.999,
        beta_min: float = 0.1,
        beta_max: float = 20.0,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ):
        if approach not in ("conditional", "joint"):
            raise ValueError("approach must be 'conditional' or 'joint'")
        if estimator not in (1, 2):
            raise ValueError("estimator must be 1 (KL form) or 2 (Gaussian reference)")
        self.approach = approach
        self.estimator = estimator
        self.sigma = sigma
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.time_dim = time_dim
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.ema_decay = ema_decay
        self.sde = VPSDE(beta_min, beta_max)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.seed = seed
        self.net: ScoreNet | None = None
        self.ema: _EMA | None = None
        self._data: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    # ------------------------------------------------------------------
    # Training (Algorithm 2)
    # ------------------------------------------------------------------

    @staticmethod
    def _standardize(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        return (a - a.mean(axis=0)) / a.std(axis=0)

    def _encodings(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample one role encoding per element (c ~ U{0,1} or U{0,1,2}) and
        return (enc, x_mask, z_mask)."""
        n_codes = 2 if self.approach == "conditional" else 3
        c = torch.randint(0, n_codes, (n,), device=self.device)
        table = torch.tensor(
            [ENC_COND_XZ, ENC_COND_Z, ENC_MARGINAL], device=self.device
        )
        enc = table[c]
        x_mask = (c == 0).float().unsqueeze(1)   # X kept only for enc [1,0,0]
        z_mask = (c <= 1).float().unsqueeze(1)   # Z zeroed only when marginalized
        return enc, x_mask, z_mask

    def fit(self, Y: np.ndarray, X: np.ndarray, Z: np.ndarray, verbose: bool = False) -> "TENDE":
        """Train the amortized score network on (Y, X, Z) triplets.

        Y: (N, Ny) future target; X: (N, Dx) source past; Z: (N, Dz) target
        past. Inputs are z-score normalized internally (TE is invariant to
        per-dimension affine rescaling of Y, X, Z).
        """
        if self.seed is not None:
            torch.manual_seed(self.seed)
        Yt = torch.tensor(self._standardize(Y), dtype=torch.float32, device=self.device)
        Xt = torch.tensor(self._standardize(X), dtype=torch.float32, device=self.device)
        Zt = torch.tensor(self._standardize(Z), dtype=torch.float32, device=self.device)
        self._data = (Yt, Xt, Zt)

        if self.hidden is None:
            # Width heuristic from the MINDE reference implementation
            # (Franzese et al., 2023), keyed on the total input dimension.
            total = Yt.shape[1] + Xt.shape[1] + Zt.shape[1]
            hidden = 64 if total <= 10 else (128 if total <= 50 else 256)
        else:
            hidden = self.hidden
        self.net = ScoreNet(
            Yt.shape[1], Xt.shape[1], Zt.shape[1],
            hidden=hidden, n_blocks=self.n_blocks, time_dim=self.time_dim,
        ).to(self.device)
        self.ema = _EMA(self.net, self.ema_decay)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        n = len(Yt)
        self.net.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                y, x, z = Yt[idx], Xt[idx], Zt[idx]
                b = len(idx)

                t = self.sde.sample_t_importance(b, device=self.device)
                eps = torch.randn_like(y)
                y_t = self.sde.diffuse(y, t, eps)
                enc, x_mask, z_mask = self._encodings(b)

                eps_hat = self.net(y_t, x * x_mask, z * z_mask, t, enc)
                loss = ((eps - eps_hat) ** 2).sum(dim=1).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                self.ema.update(self.net)
                total += loss.item() * b
            if verbose and (epoch + 1) % max(1, self.epochs // 10) == 0:
                print(f"epoch {epoch + 1}/{self.epochs}  loss {total / n:.4f}")
        return self

    # ------------------------------------------------------------------
    # Estimation (Algorithm 1)
    # ------------------------------------------------------------------

    def _scores(self, y_t, x, z, t):
        """Noise predictions for the encodings required by the estimator."""
        net = self.ema.shadow
        b = len(y_t)

        def enc(code):
            return torch.tensor(code, device=self.device).expand(b, 3)

        eps_xz = net(y_t, x, z, t, enc(ENC_COND_XZ))
        eps_z = net(y_t, torch.zeros_like(x), z, t, enc(ENC_COND_Z))
        eps_m = None
        if self.approach == "joint":
            eps_m = net(y_t, torch.zeros_like(x), torch.zeros_like(z), t, enc(ENC_MARGINAL))
        return eps_xz, eps_z, eps_m

    @torch.no_grad()
    def estimate(self, mc_iters: int = 10, batch_size: int = 4096) -> float:
        """Monte Carlo estimate of I(Y; X | Z) in nats over the fitted data.

        The time integral uses importance sampling with q(t) ∝ g_t^2/var(t):
        e(p, q) = Z_is * E_q E_data [ var(t) ||S_p - S_q||^2 / 2 ].
        """
        if self._data is None:
            raise RuntimeError("call fit() before estimate()")
        Yt, Xt, Zt = self._data
        n = len(Yt)
        z_is = self.sde.importance_normalizer

        total, count = 0.0, 0
        for _ in range(mc_iters):
            for start in range(0, n, batch_size):
                y = Yt[start : start + batch_size]
                x = Xt[start : start + batch_size]
                z = Zt[start : start + batch_size]
                b = len(y)

                t = self.sde.sample_t_importance(b, device=self.device)
                std = self.sde.std(t).unsqueeze(1)
                eps = torch.randn_like(y)
                y_t = self.sde.diffuse(y, t, eps)
                eps_xz, eps_z, eps_m = self._scores(y_t, x, z, t)

                if self.estimator == 1:
                    if self.approach == "conditional":  # Eq. (15), TENDE-c
                        val = ((eps_xz - eps_z) ** 2).sum(dim=1)
                    else:  # Eq. (17), TENDE-j
                        val = ((eps_xz - eps_m) ** 2).sum(dim=1) - (
                            (eps_z - eps_m) ** 2
                        ).sum(dim=1)
                else:
                    # Gaussian reference: score of diffused N(0, sigma^2 I) is
                    # -y_t/chi_t; var * ||S - S_ref||^2 = ||eps_hat - std*y_t/chi||^2.
                    chi = self.sde.chi(t, self.sigma).unsqueeze(1)
                    ref = std * y_t / chi
                    i_xz = ((eps_xz - ref) ** 2).sum(dim=1)
                    i_z = ((eps_z - ref) ** 2).sum(dim=1)
                    if self.approach == "conditional":  # Eq. (16), TENDEσ-c
                        val = i_xz - i_z
                    else:  # Eq. (18), TENDEσ-j
                        i_m = ((eps_m - ref) ** 2).sum(dim=1)
                        val = (i_xz - i_m) - (i_z - i_m)

                total += 0.5 * val.sum().item()
                count += b
        return z_is * total / count


def transfer_entropy(
    source: np.ndarray,
    target: np.ndarray,
    k: int = 1,
    l: int = 1,
    approach: str = "conditional",
    estimator: int = 1,
    verbose: bool = False,
    mc_iters: int = 10,
    **kwargs,
) -> float:
    """Estimate TE_{source -> target}(k, l) in nats with TENDE.

    Builds the (Y, X, Z) windows of Section 4.3.1, trains the amortized score
    network and returns the Monte Carlo TE estimate. Extra kwargs are passed
    to the TENDE constructor. For the opposite direction, swap the arguments.
    """
    Y, X, Z = build_te_windows(source, target, k=k, l=l)
    model = TENDE(approach=approach, estimator=estimator, **kwargs)
    model.fit(Y, X, Z, verbose=verbose)
    return model.estimate(mc_iters=mc_iters)
