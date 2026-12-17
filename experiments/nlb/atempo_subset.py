"""ATEMPO amortised over lag SUBSETS, not only contiguous windows (the package is untouched).

The paper's readout ranks lags by the marginal gain TE(k) - TE(k-1) of the cumulative window 1..k, i.e. the
information lag k adds GIVEN the shallower lags. For a smooth, autocorrelated source that hands the shared
information to lag 1 and under-ranks a lag that is the best predictor on its own (reaching data: lag 120 ms alone
adds R^2 0.56, but 0.015 given lags 0..100 ms). A lag budget needs I(Y; X_S | Z) for arbitrary subsets S.

The per-lag staircase encoding already has one slot per lag (0 visible, -1 masked), so a subset is just another
0/-1 pattern. This subclass mixes random subset tasks into training (`subset_frac` of each batch) and adds
`estimate_subset(lags, l)`, the same Monte Carlo estimator with the subset's encoding and input mask. The staircase
tasks are still trained, so `estimate(k, l)` keeps its meaning.

    from atempo_subset import SubsetATEMPO
    m = SubsetATEMPO(epochs=400).fit(Y, X, Z, k=K, l=L)
    m.estimate_subset([6], l=1)          # I(Y; X at lag index 6 | Z_1)   (standalone profile)
    m.estimate_subset([0, 6, 9], l=L)    # any subset: the amortised wrapper for greedy selection
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atempo.estimator import ATEMPO, build_lag_encoding  # noqa: E402


class SubsetATEMPO(ATEMPO):
    def __init__(self, *args, subset_frac: float = 0.5, small_frac: float = 0.0, small_max: int = 3, **kwargs):
        """subset_frac: share of each batch trained on random subsets; small_frac: share of THOSE drawn as
        small subsets of 1..small_max lags (uniform size), the rest with a random inclusion probability."""
        super().__init__(*args, **kwargs)
        self.small_frac, self.small_max = small_frac, small_max
        if self.encoding != "staircase":
            raise ValueError("subset training needs the per-lag staircase encoding")
        if self.approach != "conditional" or self.estimator != 1:
            raise ValueError("estimate_subset is implemented for the conditional approach, estimator 1")
        self.subset_frac = subset_frac

    # -- encodings ---------------------------------------------------------
    def _subset_enc_masks(self, sets: torch.Tensor, ll: torch.Tensor):
        """sets: (b, K) bool, lag index j visible; ll: (b,) conditioning depth. Returns (enc, x_mask, z_mask)."""
        b = sets.shape[0]
        ar_l = torch.arange(self._L, device=self.device)
        zvis = ar_l[None, :] < ll.reshape(-1, 1)
        enc = torch.cat([torch.ones(b, 1, device=self.device),
                         torch.where(sets, 0.0, -1.0), torch.where(zvis, 0.0, -1.0)], dim=1)
        x_mask = sets.float().repeat_interleave(self._nx, dim=-1)
        z_mask = zvis.float().repeat_interleave(self._nyz, dim=-1)
        return enc, x_mask, z_mask

    def _encodings(self, n: int):
        enc, x_mask, z_mask = super()._encodings(n)
        m = int(self.subset_frac * n)
        if m == 0:
            return enc, x_mask, z_mask
        # random subsets: inclusion probability per row drawn in [1/K, 0.6], at least one lag kept
        p = torch.rand(m, 1, device=self.device) * (0.6 - 1.0 / self._K) + 1.0 / self._K
        sets = torch.rand(m, self._K, device=self.device) < p
        empty = ~sets.any(1)
        if empty.any():
            sets[empty, torch.randint(0, self._K, (int(empty.sum()),), device=self.device)] = True
        ms = int(self.small_frac * m)
        if ms > 0:                                  # small subsets: size uniform in 1..small_max, lags uniform
            sizes = torch.randint(1, self.small_max + 1, (ms,), device=self.device)
            ranks = torch.rand(ms, self._K, device=self.device).argsort(dim=1).argsort(dim=1)
            sets[:ms] = ranks < sizes.reshape(-1, 1)
        ll = torch.randint(1, self._L + 1, (m,), device=self.device)
        e, xm, zm = self._subset_enc_masks(sets, ll)
        enc, x_mask, z_mask = enc.clone(), x_mask.clone(), z_mask.clone()
        enc[:m], x_mask[:m], z_mask[:m] = e, xm, zm
        return enc, x_mask, z_mask

    # -- estimation -----------------------------------------------------------
    @torch.no_grad()
    def estimate_subset(self, lags, l: int | None = None, mc_iters: int = 10, batch_size: int = 4096,
                        window: tuple[int, int] | None = None) -> float:
        """Monte Carlo estimate of I(Y; X_S | Z_{1..l}) in nats, S = set of lag INDICES (0-based block index)."""
        if self._data is None:
            raise RuntimeError("call fit() before estimate_subset()")
        l = self._L if l is None else l
        lags = sorted(set(int(j) for j in lags))
        if not lags or min(lags) < 0 or max(lags) >= self._K:
            raise ValueError(f"lag indices must lie in 0..{self._K - 1}")
        Yt, Xt, Zt = self._data
        if window is not None:
            lo, hi = window
            Yt, Xt, Zt = Yt[lo:hi], Xt[lo:hi], Zt[lo:hi]
        n = len(Yt)
        net = self.ema.shadow
        sets = torch.zeros(1, self._K, dtype=torch.bool, device=self.device); sets[0, lags] = True
        enc_s, xm_s, zm_s = self._subset_enc_masks(sets, torch.tensor([l], device=self.device))
        enc_0 = torch.tensor(build_lag_encoding(0, l, self._K, self._L, self.encoding), device=self.device)
        xm_0, zm_0 = self._masks_from_kl(0, l)
        z_is = self.sde.importance_normalizer
        total, count = 0.0, 0
        for _ in range(mc_iters):
            for start in range(0, n, batch_size):
                y, x, z = Yt[start:start + batch_size], Xt[start:start + batch_size], Zt[start:start + batch_size]
                b = len(y)
                t = self.sde.sample_t_importance(b, device=self.device)
                eps = torch.randn_like(y)
                y_t = self.sde.diffuse(y, t, eps)
                eps_xz = net(y_t, x * xm_s, z * zm_s, t, enc_s.expand(b, -1), None)
                eps_z = net(y_t, x * xm_0, z * zm_0, t, enc_0.expand(b, -1), None)
                total += 0.5 * ((eps_xz - eps_z) ** 2).sum(dim=1).sum().item()
                count += b
        return z_is * total / count

    def single_lag_profile(self, l: int = 1, **kw) -> np.ndarray:
        """I(Y; X_j | Z_{1..l}) for every lag index j: the standalone value of each lag."""
        return np.array([self.estimate_subset([j], l=l, **kw) for j in range(self._K)])

    def greedy_subsets(self, budget: int, l: int | None = None, exclude=(), **kw):
        """Forward selection by forward passes: at each step add the lag that most raises I(Y; X_S | Z)."""
        chosen, values = [], []
        for _ in range(budget):
            best, best_v = None, -np.inf
            for j in range(self._K):
                if j in chosen or j in exclude:
                    continue
                v = self.estimate_subset(chosen + [j], l=l, **kw)
                if v > best_v:
                    best, best_v = j, v
            chosen.append(best); values.append(best_v)
        return chosen, values
