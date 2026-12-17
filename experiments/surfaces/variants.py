"""Published TENDE (Galeano Munoz et al., AISTATS 2026) as a variant of the same score network.

Differences from the amortised estimator, and only these:
  * three-slot task encoding [Y learned, X present / marginalised, Z present]: the network is told nothing
    about lag depth;
  * exactly two score tasks, p(Y | X_{1:k}, Z_{1:l}) and p(Y | Z_{1:l}), so no masks are ever applied beyond
    zeroing X for the second task;
  * the inputs are exactly the k source lags and l target lags of the cell (built by build_te_windows at
    (k, l)), so one network answers one (k, l) and a TE(k, l) matrix is K x L fits.
Backbone, diffusion schedule, EMA, optimiser, epochs and the width heuristic are untouched. Importing this
module registers the "tende3" encoding with atempo.estimator (monkeypatch of two module-level functions).
"""
from __future__ import annotations

import torch

import atempo.estimator as EST

_orig_build, _orig_dim = EST.build_lag_encoding, EST.encoding_dim


def build_lag_encoding(k, l, K, L, mode="staircase"):
    if mode == "tende3":
        return [1.0, 0.0 if k > 0 else -1.0, 0.0 if l > 0 else -1.0]
    return _orig_build(k, l, K, L, mode)


def encoding_dim(K, L, mode="staircase"):
    return 3 if mode == "tende3" else _orig_dim(K, L, mode)


EST.build_lag_encoding, EST.encoding_dim = build_lag_encoding, encoding_dim


class TENDEPublished(EST.ATEMPO):
    """Fit at (k, l) on windows built at (k, l); `estimate()` with no arguments is TE(k, l)."""

    def __init__(self, **kw):
        kw.pop("encoding", None)
        super().__init__(**kw)
        self.encoding = "tende3"

    def _encodings(self, n):
        # the two published tasks only: (K, L) with everything visible, (0, L) with the source zeroed
        full = ((self._task_kl[:, 0] == self._K) & (self._task_kl[:, 1] == self._L)).nonzero()[0, 0]
        marg = ((self._task_kl[:, 0] == 0) & (self._task_kl[:, 1] == self._L)).nonzero()[0, 0]
        pick = torch.where(torch.rand(n, device=self.device) < 0.5, full, marg)
        kl = self._task_kl[pick]
        x_mask, z_mask = self._masks_from_kl(kl[:, 0], kl[:, 1])
        return self._task_encs[pick], x_mask, z_mask


class TENDEDataloader(EST.ATEMPO):
    """'TENDE with a dataloader that samples depths': one network at the full (K, L) width, the depth (k, l)
    sampled per batch element and the lags beyond it zeroed (the amortised estimator's loader), but the
    three-slot encoding of the published model, so the network is told only whether the source is present,
    never which lags are masked. The single difference from ATEMPO lag only is the per-lag encoding."""

    def __init__(self, **kw):
        kw.pop("encoding", None)
        super().__init__(**kw)
        self.encoding = "tende3"


# ----------------------------------------------------------------- "TENDE + time input": series time appended to the input
from atempo.network import ScoreNet as _ScoreNet


class ScoreNetTimeAppend(_ScoreNet):
    """The naive way to give a score network the series time: ONE MORE INPUT SLOT beside the task encoding, through
    `in_proj`, with no embedding path.  ATEMPO instead embeds series time sinusoidally and sums it into the
    diffusion-time embedding that modulates every residual block (network.py explains why).  This class is the
    ablation between the two: same backbone, time enters as a raw input feature."""

    def __init__(self, dim_y, dim_x, dim_z, hidden=128, n_blocks=2, time_dim=128, groups=8, enc_dim=3,
                 series_time=True, series_scale=100.0):
        super().__init__(dim_y, dim_x, dim_z, hidden=hidden, n_blocks=n_blocks, time_dim=time_dim, groups=groups,
                         enc_dim=enc_dim + 1, series_time=False, series_scale=series_scale)
        self.series_time = False          # the base forward must not look for an embedding path
        self.time_appended = True

    def forward(self, y, x, z, t, enc, t_series=None):
        if t_series is None:
            raise ValueError("ScoreNetTimeAppend needs the series time of every row (t_series)")
        enc = torch.cat([enc, t_series.reshape(-1, 1).to(enc.dtype)], dim=-1)
        return super().forward(y, x, z, t, enc, None)


class _TimeAppendMixin:
    """Fit with ScoreNetTimeAppend in place of ScoreNet; the estimator keeps series_time=True so every row's time is
    carried (fit, estimate, rowwise readouts) and the network receives it as an input column."""

    def __init__(self, **kw):
        kw["series_time"] = True
        super().__init__(**kw)

    def fit(self, *a, **kw):
        orig = EST.ScoreNet
        EST.ScoreNet = ScoreNetTimeAppend
        try:
            return super().fit(*a, **kw)
        finally:
            EST.ScoreNet = orig


class ATEMPOTimeAppend(_TimeAppendMixin, EST.ATEMPO):
    """ATEMPO's encoding and loader, series time as a raw input instead of the embedding path."""


class TENDEDataloaderTimeAppend(_TimeAppendMixin, TENDEDataloader):
    """'TENDE + dataloader + time input': three-slot encoding, depth-sampling loader, series time appended."""


class TENDEPublishedTimeAppend(_TimeAppendMixin, TENDEPublished):
    """Published TENDE per cell with series time appended to the input.  An ABLATION: TENDE as published has no
    time input of any kind; this is the smallest change that gives it one."""
