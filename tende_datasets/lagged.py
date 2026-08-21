"""Synthetic systems with known causal lags, for lag-identification tests.

This module is our own extension — it does NOT modify or replace te_datasim
(tende_datasets.external), which we keep verbatim for comparability with the paper and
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
from scipy import linalg, stats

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
    # bx may be a scalar (AR(1) target, the original behaviour) or a sequence
    # of AR coefficients, giving the target a memory of order len(bx). The
    # depth of that memory is what TE(k, l) saturates at in l.
    bxv = np.atleast_1d(np.asarray(bx, dtype=float))
    p_ar = len(bxv)
    for t in range(1, total):
        y[t] = by * y[t - 1] + ey[t]
        x[t] = ex[t] + sum(bxv[j] * x[t - 1 - j]
                           for j in range(min(p_ar, t)))
        for m, c in couplings.items():
            if t - m >= 0:
                x[t] += c * y[t - m]
    assert burn_in > m_max
    return x[burn_in:], y[burn_in:]


def delayed_threshold_system(
    n: int,
    m: int = 3,
    rho: float = 0.9,
    lam: float = 0.0,
    seed: int | None = None,
    burn_in: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear system with a controllable causal delay m.

    Generalizes the te_datasim / TENDE joint process (Eq. 20) so the source
    acts at lag m instead of lag 1:

        y_t = z_{t-1}                              if y_{t-1} <  lam
        y_t = rho x_{t-m} + sqrt(1-rho^2) z_{t-1}  if y_{t-1} >= lam

    with x_t, z_t iid N(0, 1). Because x is iid, x_{t-j} carries no
    information about x_{t-m} for j != m, so TE_{X->Y}(k) is exactly 0 for
    k < m and jumps to its full value at k = m — a clean step profile whose
    height is known in closed form. The regime switch makes the dependence
    nonlinear, so linear estimators (VAR/Granger) cannot recover it.
    Returns (x, y) of length n; TE_{Y->X} = 0 for all lags.
    """
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = rng.normal(size=total)
    z = rng.normal(size=total)
    y = np.zeros(total)
    for t in range(m, total):
        if y[t - 1] < lam:
            y[t] = z[t - 1]
        else:
            y[t] = rho * x[t - m] + np.sqrt(1.0 - rho**2) * z[t - 1]
    return x[burn_in:], y[burn_in:]


def delayed_threshold_ground_truth(
    k: int = 1, l: int = 1, m: int = 3, rho: float = 0.9, lam: float = 0.0
) -> tuple[float, float]:
    """Exact (TE_{X->Y}, TE_{Y->X}) at query lags (k, l) for the delayed
    threshold system: a step at k = m of height -1/2 (1-Phi(lam)) log(1-rho^2)
    (Zhang et al., 2019), zero below it. Requires l >= 1 so the regime
    indicator y_{t-1} is in the conditioning set. TE_{Y->X} = 0 always."""
    if k < m:
        return 0.0, 0.0
    te = -0.5 * (1.0 - stats.norm.cdf(lam)) * np.log(1.0 - rho**2)
    return float(te), 0.0


def multi_source_system(
    n: int,
    m: int = 3,
    n_sources: int = 5,
    c: float = 0.5,
    b_src: float = 0.4,
    b_tgt: float = 0.8,
    s_src: float = None,
    s_tgt: float = None,
    seed: int | None = None,
    burn_in: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Many candidate sources, only ONE of which is causal.

        x_j,t = b_src x_j,t-1 + eps_j          for j = 0 .. n_sources-1
        y_t   = b_tgt y_{t-1} + c x_0,{t-m} + eps_y

    Every source is an AR(1) process, so the distractors are plausible rather
    than trivially ignorable white noise; only source 0 drives the target, and
    only at delay m. Selecting features is then a 1-of-(n_sources x K) problem
    rather than 1-of-K, which is what makes including everything expensive.

    Because the distractor sources are independent of both x_0 and y, the
    analytic transfer entropy of the whole source block equals that of the
    univariate system — see multi_source_ground_truth.

    Returns (sources, target) with sources of shape (n, n_sources).
    """
    s_src = math.sqrt(0.2) if s_src is None else s_src
    s_tgt = math.sqrt(0.2) if s_tgt is None else s_tgt
    rng = np.random.default_rng(seed)
    total = n + burn_in
    X = np.zeros((total, n_sources))
    y = np.zeros(total)
    ex = rng.normal(0.0, s_src, (total, n_sources))
    ey = rng.normal(0.0, s_tgt, total)
    for t in range(1, total):
        X[t] = b_src * X[t - 1] + ex[t]
        y[t] = b_tgt * y[t - 1] + ey[t]
        if t - m >= 0:
            y[t] += c * X[t - m, 0]
    return X[burn_in:], y[burn_in:]


def multi_source_ground_truth(
    k: int = 1, l: int = 1, m: int = 3, c: float = 0.5,
    b_src: float = 0.4, b_tgt: float = 0.8,
    s_src: float = None, s_tgt: float = None,
) -> tuple[float, float]:
    """Exact (TE_{X->Y}, TE_{Y->X}) for the multi-source system.

    The distractor sources carry no information about the target, so the TE of
    the full source block reduces to the single-driver case.
    """
    s_src = math.sqrt(0.2) if s_src is None else s_src
    s_tgt = math.sqrt(0.2) if s_tgt is None else s_tgt
    _, te = lagged_linear_gaussian_ground_truth(
        k, l, couplings={m: c}, bx=b_tgt, by=b_src, sx=s_tgt, sy=s_src)
    return float(te), 0.0


def drifting_delay_system(
    n: int,
    m_early: int = 2,
    m_late: int = 5,
    switch_frac: float = 0.5,
    c: float = 0.8,
    by: float = 0.5,
    sigma: float = 0.3,
    seed: int | None = None,
    burn_in: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nonstationary system whose causal delay changes partway through.

        x_t ~ N(0, 1) iid
        y_t = by y_{t-1} + c x_{t-m(t)} + sigma eps_t
        m(t) = m_early for t < switch, m_late after

    Because x is iid, x_{t-m} is independent of the target's own past, so
    within each segment the exact profile is a clean step at that segment's
    delay (see drifting_delay_ground_truth). Returns (x, y, delay) with
    delay[t] the active delay, for scoring a window x lag surface.
    """
    rng = np.random.default_rng(seed)
    total = n + burn_in
    switch = burn_in + int(switch_frac * n)
    x = rng.normal(size=total)
    eps = rng.normal(0.0, sigma, total)
    y = np.zeros(total)
    delay = np.where(np.arange(total) < switch, m_early, m_late)
    for t in range(max(m_early, m_late), total):
        y[t] = by * y[t - 1] + c * x[t - delay[t]] + eps[t]
    return x[burn_in:], y[burn_in:], delay[burn_in:]


def drifting_delay_ground_truth(
    k: int, m: int, c: float = 0.8, sigma: float = 0.3
) -> float:
    """Exact TE_{X->Y}(k) inside a segment with active delay m: zero for
    k < m, and 1/2 log((c^2 + sigma^2)/sigma^2) once lag m is included
    (x is iid, so no other lag carries information)."""
    return 0.0 if k < m else float(0.5 * np.log((c**2 + sigma**2) / sigma**2))


def _stationary_state_cov(couplings, bx, by, sx, sy, H):
    """Stationary covariance of s_t = [x_t..x_{t-H+1}, y_t..y_{t-H+1}]."""
    A = np.zeros((2 * H, 2 * H))
    bxv = np.atleast_1d(np.asarray(bx, dtype=float))
    for j, b in enumerate(bxv):        # x_t <- sum_j b_j x_{t-1-j}
        A[0, j] = b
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
    H = max(k, l, max(couplings), np.atleast_1d(bx).size) + 1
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


# ---------------------------------------------------------------------------
# Bidirectional (feedback) coupling
# ---------------------------------------------------------------------------
# Every other system here has TE in the reverse direction EXACTLY zero, which
# makes a direction test near-vacuous: forecasting the wrong way obviously
# gains nothing. These couple both ways at different lags and strengths, so
# the asymmetry is graded and the direction question has a real answer with a
# magnitude. Ground truth stays exact -- it is still a linear Gaussian VAR, so
# both directions come from the same companion-form Lyapunov solve.

def bidirectional_system(
    n: int,
    c_xy: dict[int, float] | None = None,
    c_yx: dict[int, float] | None = None,
    bx: float = 0.5,
    by: float = 0.5,
    sx: float = 1.0,
    sy: float = 1.0,
    seed: int | None = None,
    burn_in: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """x_t = bx x_{t-1} + sum c_yx[m] y_{t-m} + ex
       y_t = by y_{t-1} + sum c_xy[m] x_{t-m} + ey

    c_xy is the X -> Y coupling, c_yx the Y -> X one. Returns (x, y)."""
    c_xy = {2: 0.5} if c_xy is None else c_xy
    c_yx = {4: 0.1} if c_yx is None else c_yx
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = np.zeros(total)
    y = np.zeros(total)
    ex, ey = rng.normal(0.0, sx, total), rng.normal(0.0, sy, total)
    m_max = max(list(c_xy) + list(c_yx))
    assert burn_in > m_max
    for t in range(m_max, total):
        x[t] = bx * x[t - 1] + ex[t] + sum(c * y[t - m] for m, c in c_yx.items())
        y[t] = by * y[t - 1] + ey[t] + sum(c * x[t - m] for m, c in c_xy.items())
    return x[burn_in:], y[burn_in:]


def _bidirectional_state_cov(c_xy, c_yx, bx, by, sx, sy, H):
    """Stationary covariance of [x_t..x_{t-H+1}, y_t..y_{t-H+1}] WITH feedback."""
    A = np.zeros((2 * H, 2 * H))
    A[0, 0] = bx
    A[H, H] = by
    for m, c in c_yx.items():
        A[0, H + m - 1] = c            # x_t <- c y_{t-m}
    for m, c in c_xy.items():
        A[H, m - 1] = c                # y_t <- c x_{t-m}
    for i in range(1, H):
        A[i, i - 1] = 1.0
        A[H + i, H + i - 1] = 1.0
    if max(abs(np.linalg.eigvals(A))) >= 1.0:
        raise ValueError("couplings give a non-stationary process")
    Q = np.zeros((2 * H, 2 * H))
    Q[0, 0] = sx ** 2
    Q[H, H] = sy ** 2
    return linalg.solve_discrete_lyapunov(A, Q)


def bidirectional_ground_truth(
    k: int = 1,
    l: int = 1,
    c_xy: dict[int, float] | None = None,
    c_yx: dict[int, float] | None = None,
    bx: float = 0.5,
    by: float = 0.5,
    sx: float = 1.0,
    sy: float = 1.0,
) -> tuple[float, float]:
    """Exact (TE_{X->Y}, TE_{Y->X}) at query lags (k, l). Both are non-zero."""
    c_xy = {2: 0.5} if c_xy is None else c_xy
    c_yx = {4: 0.1} if c_yx is None else c_yx
    H = max(k, l, max(list(c_xy) + list(c_yx))) + 1
    S = _bidirectional_state_cov(c_xy, c_yx, bx, by, sx, sy, H)

    def te(target, own, other):
        def cond_var(idx):
            c = np.array(idx)
            return S[target, target] - S[target, c] @ np.linalg.solve(
                S[np.ix_(c, c)], S[c, target])
        return 0.5 * math.log(cond_var(own) / cond_var(own + other))

    x_own = list(range(1, l + 1))
    y_own = [H + j for j in range(1, l + 1)]
    x_src = list(range(1, k + 1))
    y_src = [H + j for j in range(1, k + 1)]
    return float(te(H, y_own, x_src)), float(te(0, x_own, y_src))
