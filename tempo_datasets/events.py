"""Rare-shock system: a source that matters only at isolated event times.

    x_t ~ N(0, 1) iid,   B_t = 1[x_t > theta],   P(B_t = 1) = p
    y_t = a y_{t-1} + c B_{t-1} + sigma eps_t

The source is pure noise except when it crosses the threshold; the shock c
then propagates in the target for ~1/(1-a) steps through the target's own
AR memory. Given y_{t-1}, only the event-onset point x_{t-1} is informative,
so the local transfer entropy is concentrated at event onsets while the
propagation carries none. The single-event limit is p = 1/T (one event per
realization).

Ground truth: y_t depends on x_{t-1} only through the Bernoulli B_{t-1}
(and x is iid), so by data processing
    TE_{X->Y}(k, l) = I(Y; B),  Y | B ~ N(c B, sigma^2),  B ~ Bern(p),
a one-dimensional Gaussian-mixture mutual information, evaluated numerically.
The same integrals give the expected local TE at event and non-event windows.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def shock_system(
    n: int,
    p: float = 0.01,
    a: float = 0.98,
    c: float = 1.0,
    sigma: float = 0.2,
    seed: int | None = None,
    burn_in: int = 1000,
    single_event_at: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate the shock system; returns (x, y, events) of length n, where
    events[t] = 1 iff x_t crossed the threshold (so y_{t+1} was shocked).

    With single_event_at set, the threshold mechanism is replaced by exactly
    one forced event at that index (the p -> 1/n limit, deterministically
    placed); x is still iid noise everywhere, and at the event index its
    value is forced above the threshold for consistency.
    """
    rng = np.random.default_rng(seed)
    theta = stats.norm.ppf(1.0 - p)
    total = n + burn_in
    x = rng.normal(size=total)
    if single_event_at is not None:
        b = np.zeros(total)
        idx = burn_in + single_event_at
        b[idx] = 1.0
        x[idx] = abs(x[idx]) + theta  # consistent with B = 1[x > theta]
        x[np.arange(total) != idx] = np.minimum(x[np.arange(total) != idx], theta - 1e-9)
    else:
        b = (x > theta).astype(float)
    y = np.zeros(total)
    eps = rng.normal(0.0, sigma, total)
    for t in range(1, total):
        y[t] = a * y[t - 1] + c * b[t - 1] + eps[t]
    return x[burn_in:], y[burn_in:], b[burn_in:]


def _mixture_logpdf(y: np.ndarray, p: float, c: float, sigma: float) -> np.ndarray:
    l0 = stats.norm.logpdf(y, 0.0, sigma) + np.log1p(-p)
    l1 = stats.norm.logpdf(y, c, sigma) + np.log(p)
    return np.logaddexp(l0, l1)


def shock_ground_truth(
    p: float, c: float = 1.0, sigma: float = 0.2, n_grid: int = 200_001
) -> dict:
    """Exact TE and local-TE ground truths by 1-D numerical integration.

    Returns dict with:
      te            global TE_{X->Y} = I(Y; B) in nats
      local_event   expected local TE on event-onset windows,
                    E_{y ~ N(c, s^2)}[ log N(y; c, s) - log mix(y) ]
      local_rest    expected local TE on non-event windows (analogous)
    Note te = p * local_event + (1 - p) * local_rest.
    """
    lo, hi = min(-8 * sigma, c - 8 * sigma), max(8 * sigma, c + 8 * sigma)
    y = np.linspace(lo, hi, n_grid)
    mix = _mixture_logpdf(y, p, c, sigma)
    f1 = stats.norm.pdf(y, c, sigma)
    f0 = stats.norm.pdf(y, 0.0, sigma)
    local_event = np.trapezoid(f1 * (stats.norm.logpdf(y, c, sigma) - mix), y)
    local_rest = np.trapezoid(f0 * (stats.norm.logpdf(y, 0.0, sigma) - mix), y)
    te = p * local_event + (1.0 - p) * local_rest
    return dict(te=float(te), local_event=float(local_event), local_rest=float(local_rest))
