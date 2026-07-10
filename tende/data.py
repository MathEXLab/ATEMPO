"""Dataset construction and synthetic benchmark systems (Sections 4.3.1 and 5).

Conventions follow the paper: for TE from a source series {X_t} to a target
series {Y_t} with lags (k, l), each sample is
  Y := Y_t                (future target, R^{Ny})
  X := [X_{t-1},...,X_{t-k}]   (source past, R^{k Nx})
  Z := [Y_{t-1},...,Y_{t-l}]   (target past, R^{l Ny})
and TE_{X->Y}(k, l) = I(Y; X | Z).
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, stats


def _as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def build_te_windows(
    source: np.ndarray, target: np.ndarray, k: int = 1, l: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (Y, X, Z) triplets for estimating TE_{source -> target}(k, l).

    source: (T, Nx) or (T,); target: (T, Ny) or (T,).
    Returns Y: (N, Ny), X: (N, k*Nx), Z: (N, l*Ny) with N = T - max(k, l).
    """
    source, target = _as_2d(source), _as_2d(target)
    if len(source) != len(target):
        raise ValueError("source and target must have the same length")
    m = max(k, l)
    T = len(target)
    Y = target[m:T]
    X = np.concatenate([source[m - j : T - j] for j in range(1, k + 1)], axis=1)
    Z = np.concatenate([target[m - j : T - j] for j in range(1, l + 1)], axis=1)
    return Y, X, Z


# ---------------------------------------------------------------------------
# Synthetic systems from Section 5
# ---------------------------------------------------------------------------

def linear_gaussian_system(
    n: int,
    bx: float = 0.5,
    by: float = 0.5,
    lam: float = 0.5,
    sx: float = 1.0,
    sy: float = 1.0,
    seed: int | None = None,
    burn_in: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """VAR(1) system of Eq. (19):
        x_t = bx x_{t-1} + lam y_{t-1} + eps_x,   y_t = by y_{t-1} + eps_y.
    TE_{X->Y} = 0; TE_{Y->X} > 0 for lam != 0. Returns (x, y) of length n."""
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = np.zeros(total)
    y = np.zeros(total)
    ex = rng.normal(0.0, sx, total)
    ey = rng.normal(0.0, sy, total)
    for t in range(1, total):
        y[t] = by * y[t - 1] + ey[t]
        x[t] = bx * x[t - 1] + lam * y[t - 1] + ex[t]
    return x[burn_in:], y[burn_in:]


def joint_system(
    n: int,
    lam: float = 0.5,
    rho: float = 0.9655,
    seed: int | None = None,
    burn_in: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Threshold-coupled system of Eq. (20):
        y_t = z_{t-1}                          if y_{t-1} <  lam
        y_t = rho x_{t-1} + sqrt(1-rho^2) z_{t-1}  if y_{t-1} >= lam
    with x_t, z_t iid N(0, 1). TE_{Y->X} = 0 and
    TE_{X->Y} = -1/2 (1 - Phi(lam)) log(1 - rho^2)."""
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = rng.normal(size=total)
    z = rng.normal(size=total)
    y = np.zeros(total)
    for t in range(1, total):
        if y[t - 1] < lam:
            y[t] = z[t - 1]
        else:
            y[t] = rho * x[t - 1] + np.sqrt(1.0 - rho**2) * z[t - 1]
    return x[burn_in:], y[burn_in:]


# ---------------------------------------------------------------------------
# Ground truths
# ---------------------------------------------------------------------------

def linear_gaussian_ground_truth(
    bx: float = 0.5, by: float = 0.5, lam: float = 0.5, sx: float = 1.0, sy: float = 1.0
) -> tuple[float, float]:
    """Exact (TE_{X->Y}, TE_{Y->X}) for the VAR(1) system.

    The process is Markov of order 1, so the values hold for any lags
    k, l >= 1. TE_{X->Y} = 0 by construction, and for jointly Gaussian
    variables TE_{Y->X} = 1/2 log(Var(x_t | x_{t-1}) / Var(x_t | x_{t-1}, y_{t-1}))
    with the stationary covariance obtained from the discrete Lyapunov equation.
    """
    A = np.array([[bx, lam], [0.0, by]])
    Q = np.diag([sx**2, sy**2])
    S = linalg.solve_discrete_lyapunov(A, Q)  # stationary Cov([x, y])
    var_y_given_x = S[1, 1] - S[0, 1] ** 2 / S[0, 0]
    te_yx = 0.5 * np.log((lam**2 * var_y_given_x + sx**2) / sx**2)
    return 0.0, float(te_yx)


def joint_ground_truth(lam: float = 0.5, rho: float = 0.9655) -> tuple[float, float]:
    """Exact (TE_{X->Y}, TE_{Y->X}) for the joint system (Zhang et al., 2019)."""
    te_xy = -0.5 * (1.0 - stats.norm.cdf(lam)) * np.log(1.0 - rho**2)
    return float(te_xy), 0.0


# ---------------------------------------------------------------------------
# Stacking constructions (Section 5.1)
# ---------------------------------------------------------------------------

def stack_redundant(series: np.ndarray, d: int, seed: int | None = None) -> np.ndarray:
    """Append d independent Gaussian white-noise dimensions (Eq. 21).
    Leaves the transfer entropy unchanged."""
    rng = np.random.default_rng(seed)
    series = _as_2d(series)
    noise = rng.normal(size=(len(series), d))
    return np.concatenate([series, noise], axis=1)


def stack_linear(replicates: list[np.ndarray]) -> np.ndarray:
    """Stack independent replicates side by side (Eq. 22).
    Transfer entropy becomes additive across the replicates."""
    return np.concatenate([_as_2d(r) for r in replicates], axis=1)
