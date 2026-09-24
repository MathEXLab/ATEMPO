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

Variable-lag extension (the amortization across lags suggested in the paper's
conclusion): windows are built once at maximum lags (K, L), the encoding is
per lag rather than per variable, and training samples score tasks over lag
pairs. Using fewer lags than the maximum is a marginalization of the deeper
lags, so a single trained network can answer TE(k, l) for every k <= K,
l <= L at estimation time (see ``transfer_entropy_profile``).
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from .data import build_te_windows
from .network import ScoreNet
from .sde import VPSDE

# Original Implementation - Now not needed (roles are now encoded per lag; see
# build_lag_encoding, which reproduces these exact vectors when K = L = 1)
# ENC_COND_XZ = (1.0, 0.0, 0.0)    # score of p(Y | X, Z)
# ENC_COND_Z = (1.0, -1.0, 0.0)    # score of p(Y | Z)
# ENC_MARGINAL = (1.0, -1.0, -1.0) # score of p(Y)


# Added to incorporate per-lag role encodings to enable variable (k, l):
# the encoding vector has 1 + K + L slots (Y, source lags 1..K, target lags
# 1..L). Entry 0 is always 1 (Y is the scored variable); a lag entry is 0 when
# that lag is visible (conditioning) and -1 when it is marginalized (input
# zeroed). Using only k <= K source lags and l <= L target lags is exactly a
# marginalization of the deeper lags, so one network amortizes every score
# needed for the full TE lag surface. For K = L = 1 this reduces to the
# original three encodings: (1,1) -> [1,0,0], (0,1) -> [1,-1,0],
# (0,0) -> [1,-1,-1].
def _fourier(v: float, n_freq: int) -> list[float]:
    import math
    out = [v]
    for f in range(1, n_freq + 1):
        out += [math.sin(math.pi * f * v), math.cos(math.pi * f * v)]
    return out


def encoding_dim(K: int, L: int, mode: str = "staircase") -> int:
    if mode == "fourier":
        return 1 + 2 * (1 + 2 * 4)
    return 1 + K + L


def build_lag_encoding(k: int, l: int, K: int, L: int, mode: str = "staircase") -> list[float]:
    """Task encoding of the score for lag pair (k, l) on a (K, L) grid.

    ``staircase`` is the estimator's encoding: one slot per lag, 0 where the lag
    is visible and -1 where it is masked, so enc(k, l) and enc(0, l) differ in k
    slots and sit at L2 distance sqrt(k). The two alternatives exist for the
    encoding ablation (experiments/synth_encoding.py) and hold that distance
    bounded: ``normed`` puts 1/sqrt(k) on the active slots (distance exactly 1
    for every k); ``fourier`` encodes k/K and l/L with sinusoidal features
    (fixed width, distance bounded and smooth in k).
    """
    if mode == "staircase":
        enc = [1.0]
        enc += [0.0 if j < k else -1.0 for j in range(K)]
        enc += [0.0 if j < l else -1.0 for j in range(L)]
        return enc
    if mode == "normed":
        sk, sl = max(k, 1) ** 0.5, max(l, 1) ** 0.5
        enc = [1.0]
        enc += [1.0 / sk if j < k else 0.0 for j in range(K)]
        enc += [1.0 / sl if j < l else 0.0 for j in range(L)]
        return enc
    if mode == "fourier":
        return [1.0] + _fourier(k / max(K, 1), 4) + _fourier(l / max(L, 1), 4)
    raise ValueError(f"unknown encoding {mode!r}")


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


class ATEMPO:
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
        # Added: condition on SERIES time so one fit represents TE(k, l, t).
        # See network.ScoreNet -- t gets the diffusion-time conditioning path.
        series_time: bool = False,
        series_scale: float = 100.0,
        # Task encoding of (k, l); "staircase" is the estimator, the others are
        # for the encoding ablation only. See build_lag_encoding.
        encoding: str = "staircase",
    ):
        if encoding not in ("staircase", "normed", "fourier"):
            raise ValueError("encoding must be 'staircase', 'normed' or 'fourier'")
        self.encoding = encoding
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
        self.series_time = series_time
        self.series_scale = series_scale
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

    # Added to enable estimation on held-out windows (memorization-gap
    # metric): standardization statistics are fitted on the training windows
    # and reapplied verbatim to any new windows.
    def _fit_standardize(self, name: str, a: np.ndarray) -> torch.Tensor:
        a = np.asarray(a, dtype=np.float64)
        mean, std = a.mean(axis=0), a.std(axis=0)
        self._norm[name] = (mean, std)
        return torch.tensor((a - mean) / std, dtype=torch.float32, device=self.device)

    def _apply_standardize(self, name: str, a: np.ndarray) -> torch.Tensor:
        mean, std = self._norm[name]
        return torch.tensor((np.asarray(a, dtype=np.float64) - mean) / std,
                            dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def estimate_on(self, Y: np.ndarray, X: np.ndarray, Z: np.ndarray, **kwargs) -> float:
        """TE estimate on windows that were NOT used for fitting (e.g. a
        held-out half), standardized with the training statistics. Accepts
        the same keyword arguments as estimate()."""
        if self._data is None:
            raise RuntimeError("call fit() before estimate_on()")
        saved = self._data
        try:
            self._data = (self._apply_standardize("Y", Y),
                          self._apply_standardize("X", X),
                          self._apply_standardize("Z", Z))
            return self.estimate(**kwargs)
        finally:
            self._data = saved

    # Original Implementation - Now not needed (superseded by per-lag task
    # sampling below; for K = L = 1 the new sampler draws from exactly the
    # same encodings, so the original behavior is recovered as a special case)
    # def _encodings(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    #     """Sample one role encoding per element (c ~ U{0,1} or U{0,1,2}) and
    #     return (enc, x_mask, z_mask)."""
    #     n_codes = 2 if self.approach == "conditional" else 3
    #     c = torch.randint(0, n_codes, (n,), device=self.device)
    #     table = torch.tensor(
    #         [ENC_COND_XZ, ENC_COND_Z, ENC_MARGINAL], device=self.device
    #     )
    #     enc = table[c]
    #     x_mask = (c == 0).float().unsqueeze(1)   # X kept only for enc [1,0,0]
    #     z_mask = (c <= 1).float().unsqueeze(1)   # Z zeroed only when marginalized
    #     return enc, x_mask, z_mask

    # Added to incorporate per-lag input masks to enable variable (k, l)
    def _masks_from_kl(self, kk, ll) -> tuple[torch.Tensor, torch.Tensor]:
        """0/1 input masks for lag pair(s) (kk, ll): source lags j < kk and
        target lags j < ll are visible, expanded to the flattened per-lag block
        widths. Built from the integers rather than read off the encoding sign,
        so the encoding can be any function of (k, l) (see build_lag_encoding);
        for the staircase encoding the two are identical."""
        ar_k = torch.arange(self._K, device=self.device)
        ar_l = torch.arange(self._L, device=self.device)
        kk = torch.as_tensor(kk, device=self.device).reshape(-1, 1)
        ll = torch.as_tensor(ll, device=self.device).reshape(-1, 1)
        x_mask = (ar_k[None, :] < kk).float().repeat_interleave(self._nx, dim=-1)
        z_mask = (ar_l[None, :] < ll).float().repeat_interleave(self._nyz, dim=-1)
        return x_mask, z_mask

    # Added to incorporate (k, l) task sampling to enable variable (k, l):
    # Algorithm 2's discrete c collapses into a draw over lag pairs — c=0 is
    # (k, l) = (K, L), c=1 is k = 0 (source fully marginalized), c=2 is
    # (0, 0). Sampling uniformly over the task table trains every score
    # needed for the whole TE lag surface with one network.
    def _encodings(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample one (k, l) score task per element from the task table and
        return (enc, x_mask, z_mask)."""
        idx = torch.randint(0, len(self._task_encs), (n,), device=self.device)
        enc = self._task_encs[idx]
        kl = self._task_kl[idx]
        x_mask, z_mask = self._masks_from_kl(kl[:, 0], kl[:, 1])
        return enc, x_mask, z_mask

    # Original Implementation - Now not needed
    # def fit(self, Y: np.ndarray, X: np.ndarray, Z: np.ndarray, verbose: bool = False) -> "ATEMPO":
    # Added k, l parameters to incorporate the lag structure of X and Z to enable variable (k, l)
    def fit(
        self, Y: np.ndarray, X: np.ndarray, Z: np.ndarray,
        k: int = 1, l: int = 1, verbose: bool = False,
        t_series: np.ndarray | None = None,
    ) -> "ATEMPO":
        """Train the amortized score network on (Y, X, Z) triplets.

        Y: (N, Ny) future target; X: (N, Dx) source past; Z: (N, Dz) target
        past. Inputs are z-score normalized internally (TE is invariant to
        per-dimension affine rescaling of Y, X, Z).

        k, l give the lag structure of the flattened X and Z blocks (as built
        by ``build_te_windows``, lag-major order). They become the training
        maxima (K, L): ``estimate`` can then query any lag pair up to them.
        """
        if self.seed is not None:
            torch.manual_seed(self.seed)
        # Original Implementation - Now not needed
        # Yt = torch.tensor(self._standardize(Y), dtype=torch.float32, device=self.device)
        # Xt = torch.tensor(self._standardize(X), dtype=torch.float32, device=self.device)
        # Zt = torch.tensor(self._standardize(Z), dtype=torch.float32, device=self.device)
        # Added to store the training normalization statistics so held-out
        # windows can be standardized identically (memorization-gap metric)
        self._norm = {}
        Yt = self._fit_standardize("Y", Y)
        Xt = self._fit_standardize("X", X)
        Zt = self._fit_standardize("Z", Z)
        self._data = (Yt, Xt, Zt)
        # Series time: where each window sits in the recording, in [0, 1].
        # Defaults to the window's own index, which is the natural choice when
        # windows come from one contiguous series.
        if self.series_time:
            ts = (np.arange(len(Y), dtype=np.float32) / max(len(Y) - 1, 1)
                  if t_series is None else np.asarray(t_series, np.float32))
            self._t_series = torch.tensor(ts, dtype=torch.float32,
                                          device=self.device)
        else:
            self._t_series = None

        # Added to incorporate per-lag block sizes and the (k, l) score task
        # table to enable variable (k, l)
        if Xt.shape[1] % k or Zt.shape[1] % l:
            raise ValueError("X (resp. Z) width must be divisible by k (resp. l)")
        self._K, self._L = k, l
        self._nx = Xt.shape[1] // k    # per-lag source dimension Nx
        self._nyz = Zt.shape[1] // l   # per-lag target dimension Ny
        kls = [(kk, ll) for kk in range(0, k + 1) for ll in range(1, l + 1)]
        if self.approach == "joint":
            kls.append((0, 0))                           # marginal score of Y
        tasks = [build_lag_encoding(kk, ll, k, l, self.encoding) for kk, ll in kls]
        self._task_encs = torch.tensor(tasks, device=self.device)
        self._task_kl = torch.tensor(kls, device=self.device, dtype=torch.long)

        if self.hidden is None:
            # Width heuristic from the MINDE reference implementation
            # (Franzese et al., 2023), keyed on the total input dimension.
            total = Yt.shape[1] + Xt.shape[1] + Zt.shape[1]
            hidden = 64 if total <= 10 else (128 if total <= 50 else 256)
        else:
            hidden = self.hidden
        # Original Implementation - Now not needed
        # self.net = ScoreNet(
        #     Yt.shape[1], Xt.shape[1], Zt.shape[1],
        #     hidden=hidden, n_blocks=self.n_blocks, time_dim=self.time_dim,
        # ).to(self.device)
        # Added enc_dim to incorporate the wider per-lag encoding (1 + K + L slots) to enable variable (k, l)
        self.net = ScoreNet(
            Yt.shape[1], Xt.shape[1], Zt.shape[1],
            hidden=hidden, n_blocks=self.n_blocks, time_dim=self.time_dim,
            enc_dim=encoding_dim(k, l, self.encoding),
            # Added: condition on series time so one fit gives TE(k, l, t)
            series_time=self.series_time,
            series_scale=self.series_scale,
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

                ts = self._t_series[idx] if self._t_series is not None else None
                eps_hat = self.net(y_t, x * x_mask, z * z_mask, t, enc, ts)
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

    # Original Implementation - Now not needed
    # def _scores(self, y_t, x, z, t):
    #     """Noise predictions for the encodings required by the estimator."""
    #     net = self.ema.shadow
    #     b = len(y_t)
    #
    #     def enc(code):
    #         return torch.tensor(code, device=self.device).expand(b, 3)
    #
    #     eps_xz = net(y_t, x, z, t, enc(ENC_COND_XZ))
    #     eps_z = net(y_t, torch.zeros_like(x), z, t, enc(ENC_COND_Z))
    #     eps_m = None
    #     if self.approach == "joint":
    #         eps_m = net(y_t, torch.zeros_like(x), torch.zeros_like(z), t, enc(ENC_MARGINAL))
    #     return eps_xz, eps_z, eps_m

    # Added (k, l) query arguments to incorporate lag selection at estimation
    # time to enable variable (k, l)
    def _scores(self, y_t, x, z, t, k, l, t_series=None):
        """Noise predictions for the encodings required by the estimator at
        the queried lag pair: (k, l), its source-marginalized counterpart
        (0, l), and for the joint approach the marginal (0, 0)."""
        net = self.ema.shadow
        b = len(y_t)

        def run(kk, ll):
            enc = torch.tensor(
                build_lag_encoding(kk, ll, self._K, self._L, self.encoding), device=self.device
            )
            x_mask, z_mask = self._masks_from_kl(kk, ll)
            return net(y_t, x * x_mask, z * z_mask, t, enc.expand(b, -1),
                       t_series)

        eps_xz = run(k, l)
        eps_z = run(0, l)
        eps_m = run(0, 0) if self.approach == "joint" else None
        return eps_xz, eps_z, eps_m

    # Original Implementation - Now not needed
    # def estimate(self, mc_iters: int = 10, batch_size: int = 4096) -> float:
    # Added k, l query parameters to enable variable (k, l)
    @torch.no_grad()
    def estimate(
        self, mc_iters: int = 10, batch_size: int = 4096,
        k: int | None = None, l: int | None = None,
        window: tuple[int, int] | None = None, at_time: float | None = None,
    ) -> float:
        """Monte Carlo estimate of I(Y; X_{1:k} | Z_{1:l}) in nats over the
        fitted data; k, l default to the training maxima (K, L).

        The time integral uses importance sampling with q(t) ∝ g_t^2/var(t):
        e(p, q) = Z_is * E_q E_data [ var(t) ||S_p - S_q||^2 / 2 ].
        """
        if self._data is None:
            raise RuntimeError("call fit() before estimate()")
        # Added to incorporate lag-pair queries to enable variable (k, l)
        k = self._K if k is None else k
        l = self._L if l is None else l
        if not (1 <= k <= self._K and 1 <= l <= self._L):
            raise ValueError(f"queried lags ({k}, {l}) outside trained range "
                             f"(1..{self._K}, 1..{self._L})")
        Yt, Xt, Zt = self._data
        # TE(k, l, t) is a property of the conditional distribution AT time t,
        # so the integrand is averaged over windows LOCAL to t while the
        # network is told which t. Parameters are shared across the recording;
        # the expectation is not. `window` selects those rows, `at_time` is the
        # value fed to the series-time embedding (defaults to the window's
        # midpoint, which is what you want when the two agree).
        if window is not None:
            lo, hi = window
            Yt, Xt, Zt = Yt[lo:hi], Xt[lo:hi], Zt[lo:hi]
            if at_time is None and self._t_series is not None:
                at_time = float(self._t_series[lo:hi].mean().item())
        n = len(Yt)
        ts_val = None
        if self.series_time and at_time is not None:
            ts_val = torch.full((1,), float(at_time), device=self.device)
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
                # Original Implementation - Now not needed
                # eps_xz, eps_z, eps_m = self._scores(y_t, x, z, t)
                # Added (k, l) to incorporate lag-pair queries to enable variable (k, l)
                ts_b = ts_val.expand(b) if ts_val is not None else None
                eps_xz, eps_z, eps_m = self._scores(y_t, x, z, t, k, l, ts_b)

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

    # Added to incorporate local (per-window) transfer entropy for
    # event-detection experiments: the same Monte Carlo integrand as
    # estimate(), but kept per data window instead of averaged over the
    # dataset. The values average to the global TE, decomposing it in time;
    # spikes mark windows where the source was actually informative.
    @torch.no_grad()
    def local_estimate(
        self, mc_iters: int = 30, batch_size: int = 4096,
        k: int | None = None, l: int | None = None,
    ) -> np.ndarray:
        """Per-window Monte Carlo estimates of the estimator-1 integrand
        (score-difference form), averaged over mc_iters diffusion draws.
        Returns an array of length N aligned with the fitted windows;
        its mean is the global estimate of I(Y; X_{1:k} | Z_{1:l})."""
        if self._data is None:
            raise RuntimeError("call fit() before local_estimate()")
        k = self._K if k is None else k
        l = self._L if l is None else l
        Yt, Xt, Zt = self._data
        # TE(k, l, t) is a property of the conditional distribution AT time t,
        # so the integrand is averaged over windows LOCAL to t while the
        # network is told which t. Parameters are shared across the recording;
        # the expectation is not. `window` selects those rows, `at_time` is the
        # value fed to the series-time embedding (defaults to the window's
        # midpoint, which is what you want when the two agree).
        if window is not None:
            lo, hi = window
            Yt, Xt, Zt = Yt[lo:hi], Xt[lo:hi], Zt[lo:hi]
            if at_time is None and self._t_series is not None:
                at_time = float(self._t_series[lo:hi].mean().item())
        n = len(Yt)
        ts_val = None
        if self.series_time and at_time is not None:
            ts_val = torch.full((1,), float(at_time), device=self.device)
        z_is = self.sde.importance_normalizer
        acc = torch.zeros(n, device=self.device)
        for _ in range(mc_iters):
            for start in range(0, n, batch_size):
                y = Yt[start : start + batch_size]
                x = Xt[start : start + batch_size]
                z = Zt[start : start + batch_size]
                t = self.sde.sample_t_importance(len(y), device=self.device)
                eps = torch.randn_like(y)
                y_t = self.sde.diffuse(y, t, eps)
                eps_xz, eps_z, _ = self._scores(y_t, x, z, t, k, l)
                acc[start : start + len(y)] += 0.5 * ((eps_xz - eps_z) ** 2).sum(dim=1)
        return (z_is * acc / mc_iters).cpu().numpy()

    # Added to incorporate the (window x lag) local surface: local_estimate
    # swept over source lags, so one trained model answers *which lag*
    # carried information at *which moment*.
    def local_profile(self, mc_iters: int = 30, l: int | None = None,
                      max_k: int | None = None, **kwargs) -> np.ndarray:
        """Local TE for every window and every k = 1..max_k.

        Returns L with shape (n_windows, max_k), L[i, k-1] = local TE of
        window i using k source lags. Column means equal the usual TE(k)
        profile; differences along k localize each lag's contribution in time.
        """
        K = self._K if max_k is None else max_k
        return np.stack(
            [self.local_estimate(mc_iters=mc_iters, k=k, l=l, **kwargs)
             for k in range(1, K + 1)],
            axis=1,
        )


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
    model = ATEMPO(approach=approach, estimator=estimator, **kwargs)
    # Original Implementation - Now not needed
    # model.fit(Y, X, Z, verbose=verbose)
    # Added k, l to incorporate the lag structure to enable variable (k, l)
    model.fit(Y, X, Z, k=k, l=l, verbose=verbose)
    return model.estimate(mc_iters=mc_iters)


# Added to incorporate lag amortization (paper conclusion: "amortization
# across lags") to enable variable (k, l): one training run at the maximum
# lags returns the full TE lag surface via forward passes only.
def transfer_entropy_profile(
    source: np.ndarray,
    target: np.ndarray,
    max_k: int = 1,
    max_l: int = 1,
    approach: str = "conditional",
    estimator: int = 1,
    verbose: bool = False,
    mc_iters: int = 10,
    **kwargs,
) -> np.ndarray:
    """Estimate TE_{source -> target}(k, l) for every 1 <= k <= max_k and
    1 <= l <= max_l with a single amortized model.

    Returns an array te of shape (max_k, max_l) with te[k-1, l-1] =
    TE(k, l) in nats. Extra kwargs are passed to the TENDE constructor.
    Note the number of amortized score tasks grows as (max_k+1)*max_l, so
    larger grids may need more ``epochs`` for the same per-task accuracy.
    """
    Y, X, Z = build_te_windows(source, target, k=max_k, l=max_l)
    model = ATEMPO(approach=approach, estimator=estimator, **kwargs)
    model.fit(Y, X, Z, k=max_k, l=max_l, verbose=verbose)
    te = np.zeros((max_k, max_l))
    for kk in range(1, max_k + 1):
        for ll in range(1, max_l + 1):
            te[kk - 1, ll - 1] = model.estimate(mc_iters=mc_iters, k=kk, l=ll)
    return te


def transfer_entropy_over_time(
    source, target, max_k: int = 6, max_l: int = 3, n_windows: int = 8,
    epochs: int = 400, seed: int | None = 0, **kwargs,
):
    """ONE fit that yields TE(k, l) at several points in time: TE(k, l, t).

    The delay-tracking counterpart of `transfer_entropy_profile`. SUMMARY §4.7
    found that a single globally-trained model reports one POOLED delay and
    cannot track a varying one, while refitting per window can — but §4.14 then
    hit the bind that short windows fall below the detection floor of §4.8.

    Conditioning the score network on series time is the way out: one model,
    so every window borrows FITTING strength from the others, while the time
    input keeps their conditional distributions distinct. The expectation
    defining each window's TE still uses only that window's data.

    Returns (M, centres) with M[w] the (max_k, max_l) matrix for window w and
    centres[w] its midpoint index in the original series.
    """
    import numpy as np

    Y, X, Z = build_te_windows(source, target, k=max_k, l=max_l)
    model = ATEMPO(epochs=epochs, seed=seed, series_time=True, **kwargs)
    model.fit(Y, X, Z, k=max_k, l=max_l)

    n = len(Y)
    edges = np.linspace(0, n, n_windows + 1).astype(int)
    mats, centres = [], []
    for w in range(n_windows):
        lo, hi = int(edges[w]), int(edges[w + 1])
        M = np.array([[model.estimate(k=k, l=l, window=(lo, hi))
                       for l in range(1, max_l + 1)]
                      for k in range(1, max_k + 1)])
        mats.append(M)
        centres.append((lo + hi) // 2)
    return np.stack(mats), np.array(centres)


# Back-compat: the class was called TENDE before the method was named.
TENDE = ATEMPO
