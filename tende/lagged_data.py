"""Synthetic systems with known causal lags, for lag-identification tests.

This module is our own extension — it does NOT modify or replace te_datasim
(tende.agm_data), which we keep verbatim for comparability with the paper and
other estimators. The system generalizes the AGM-TE linear Gaussian benchmark
by allowing the source to couple at arbitrary (possibly multiple) delays:

    x_t = b_x x_{t-1} + sum_j  c_j * y_{t-m_j} + eps_x
    y_t = b_y y_{t-1} + eps_y

so TE_{X->Y} = 0 and TE_{Y->X}(k, l) has a known lag structure:
  - b_y = 0 (white driver):    TE(k) = 0 for k < m and jumps at k = m.
  - b_y != 0 (AR(1) driver):   TE(k) rises gradually and saturates at k = m.

Ground truth for any query lags (k, l) is exact: the system is a linear
Gaussian VAR, so TE(k, l) = 1/2 log( Var(x_t | x-past) / Var(x_t | x-past,
y-past) ) with conditional variances from the stationary covariance of the
companion-form state (discrete Lyapunov equation).

Default parameters match the AGM-TE benchmark (b_x=0.8, b_y=0.4, var=0.2,
coupling 0.5), so with couplings={1: 0.5} the ground truth reproduces the
paper's 0.1276.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg

AGM_PARAMS = dict(bx=0.8, by=0.4, sx=math.sqrt(0.2), sy=math.sqrt(0.2))


def lagged_linear_gaussian_system(
    n: int,
    couplings: dict[int, float] | None = None,
    bx: float = AGM_PARAMS["bx"],
    by: float = AGM_PARAMS["by"],
    sx: float = AGM_PARAMS["sx"],
    sy: float = AGM_PARAMS["sy"],
    seed: int | None = None,
    burn_in: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the lagged system. couplings maps delay m (>= 1) to coupling
    strength c_m; default {2: 0.5}. Returns (x, y), each of length n."""
    couplings = {2: 0.5} if couplings is None else couplings
    if min(couplings) < 1:
        raise ValueError("coupling lags must be >= 1")
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = np.zeros(total)
    y = np.zeros(total)
    ex = rng.normal(0.0, sx, total)
    ey = rng.normal(0.0, sy, total)
    m_max = max(couplings)
    for t in range(1, total):
        y[t] = by * y[t - 1] + ey[t]
        x[t] = bx * x[t - 1] + ex[t]
        for m, c in couplings.items():
            if t - m >= 0:
                x[t] += c * y[t - m]
    assert burn_in > m_max
    return x[burn_in:], y[burn_in:]


def _stationary_state_cov(couplings, bx, by, sx, sy, H):
    """Stationary covariance of s_t = [x_t..x_{t-H+1}, y_t..y_{t-H+1}]."""
    A = np.zeros((2 * H, 2 * H))
    A[0, 0] = bx                       # x_t <- b_x x_{t-1}
    for m, c in couplings.items():
        A[0, H + m - 1] = c            # x_t <- c_m y_{t-m}
    A[H, H] = by                       # y_t <- b_y y_{t-1}
    for i in range(1, H):              # shift registers
        A[i, i - 1] = 1.0
        A[H + i, H + i - 1] = 1.0
    Q = np.zeros((2 * H, 2 * H))
    Q[0, 0] = sx**2
    Q[H, H] = sy**2
    return linalg.solve_discrete_lyapunov(A, Q)


def lagged_linear_gaussian_ground_truth(
    k: int = 1,
    l: int = 1,
    couplings: dict[int, float] | None = None,
    bx: float = AGM_PARAMS["bx"],
    by: float = AGM_PARAMS["by"],
    sx: float = AGM_PARAMS["sx"],
    sy: float = AGM_PARAMS["sy"],
) -> tuple[float, float]:
    """Exact (TE_{X->Y}, TE_{Y->X}) at query lags (k, l).

    TE_{Y->X}(k, l) = 1/2 log( Var(x_t | x_{t-1:t-l}) /
                               Var(x_t | x_{t-1:t-l}, y_{t-1:t-k}) ),
    computed from the stationary companion-state covariance. TE_{X->Y} = 0
    by construction.
    """
    couplings = {2: 0.5} if couplings is None else couplings
    H = max(k, l, max(couplings)) + 1
    S = _stationary_state_cov(couplings, bx, by, sx, sy, H)

    # indices in the state: x_t -> 0, x_{t-i} -> i, y_{t-j} -> H + j
    x_past = list(range(1, l + 1))
    y_past = [H + j for j in range(1, k + 1)]

    def cond_var(cond_idx):
        c = np.array(cond_idx)
        schur = S[0, c] @ np.linalg.solve(S[np.ix_(c, c)], S[c, 0])
        return S[0, 0] - schur

    te_yx = 0.5 * np.log(cond_var(x_past) / cond_var(x_past + y_past))
    return 0.0, float(te_yx)
