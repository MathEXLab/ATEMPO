"""Windowing: turn a pair of time series into (Y, X, Z) estimation triplets.

Conventions follow the paper: for TE from a source {X_t} to a target {Y_t}
with lags (k, l), each sample is

    Y := Y_t                      future target,  R^{Ny}
    X := [X_{t-1},...,X_{t-k}]    source past,    R^{k Nx}
    Z := [Y_{t-1},...,Y_{t-l}]    target past,    R^{l Ny}

and TE_{X->Y}(k, l) = I(Y; X | Z). Blocks are laid out lag-major, which is
what the per-lag encoding in `network` indexes into.

Synthetic systems previously in this module now live in the `datasets`
package; this file is estimator-side only.
"""

from __future__ import annotations

import numpy as np


def _as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def build_te_windows(source, target, k: int = 1, l: int = 1):
    """(Y, X, Z) triplets for estimating TE_{source -> target}(k, l).

    source: (T, Nx) or (T,); target: (T, Ny) or (T,).
    Returns Y (N, Ny), X (N, k*Nx), Z (N, l*Ny) with N = T - max(k, l).
    """
    source, target = _as_2d(source), _as_2d(target)
    if len(source) != len(target):
        raise ValueError("source and target must have the same length")
    m = max(k, l)
    if len(target) <= m:
        raise ValueError(
            f"need more than max(k, l) = {m} samples, got {len(target)}")
    T = len(target)
    Y = target[m:T]
    X = np.concatenate([source[m - j: T - j] for j in range(1, k + 1)], axis=1)
    Z = np.concatenate([target[m - j: T - j] for j in range(1, l + 1)], axis=1)
    return Y, X, Z
