"""Systems whose coupling is invisible to a mean regression.

Every other system in this repo plants its delay in the CONDITIONAL MEAN, so a
plain OLS regression of the target on all candidate source lags recovers the
delay from the largest t-statistic — no transfer entropy required. That makes
those benchmarks unable to discriminate a TE estimator from linear regression
(SUMMARY §5.2).

These two put the dependence somewhere a mean regression cannot see:

    squared      y_t = b_y y_{t-1} + c (x_{t-m}^2 - 1) + sigma eps_t
    volatility   y_t = b_y y_{t-1} + exp(c x_{t-m} / 2) eps_t

In both, x is i.i.d. standard normal, so `Cov(y_t, x_{t-m}) = 0` exactly — the
first because x^2 is even and E[x^3] = 0, the second because x_{t-m} moves only
the scale of a zero-mean variable. The dependence is real (the conditional
distribution of y_t genuinely depends on x_{t-m}), it is simply not linear.

GROUND TRUTH is exact up to one-dimensional quadrature. Conditioning on
y_{t-1} removes the AR term exactly, and x is white, so for l >= 1

    r := y_t - b_y y_{t-1}   is independent of y_{t-2}, y_{t-3}, ...

which makes TE flat in l. Writing r as a Gaussian mixture indexed by x_{t-m},

    TE(k, l) = h(r) - h(r | x_{t-m})    for k >= m,  0 for k < m

with h(r) obtained by Gauss-Hermite quadrature over x and trapezoidal
integration over r. For the volatility system h(r | x) has a closed form,
0.5 log(2 pi e), because E[log Var] = c E[x] = 0.

TE is therefore EXACTLY ZERO for every k < m, exactly as in the white-driver
linear system, so the lag profile has a clean step at the true delay.
"""

from __future__ import annotations

import math

import numpy as np

SQ_PARAMS = dict(m=20, c=0.8, by=0.5, sigma=0.3)
VOL_PARAMS = dict(m=20, c=1.0, by=0.3)


# ----------------------------------------------------------------- simulators

def squared_coupling_system(n, m=SQ_PARAMS["m"], c=SQ_PARAMS["c"],
                            by=SQ_PARAMS["by"], sigma=SQ_PARAMS["sigma"],
                            seed=None, burn_in=1000):
    """y_t = by y_{t-1} + c (x_{t-m}^2 - 1) + sigma eps.  Returns (x, y)."""
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = rng.normal(size=total)
    eps = rng.normal(0.0, sigma, total)
    y = np.zeros(total)
    for t in range(1, total):
        drive = c * (x[t - m] ** 2 - 1.0) if t - m >= 0 else 0.0
        y[t] = by * y[t - 1] + drive + eps[t]
    assert burn_in > m
    return x[burn_in:], y[burn_in:]


def volatility_coupling_system(n, m=VOL_PARAMS["m"], c=VOL_PARAMS["c"],
                               by=VOL_PARAMS["by"], seed=None, burn_in=1000):
    """y_t = by y_{t-1} + exp(c x_{t-m}/2) eps.  Returns (x, y).

    x_{t-m} drives the conditional VARIANCE of y_t and leaves its mean at
    by*y_{t-1}: a volatility spillover, the textbook motivation for TE.
    """
    rng = np.random.default_rng(seed)
    total = n + burn_in
    x = rng.normal(size=total)
    eps = rng.normal(size=total)
    y = np.zeros(total)
    for t in range(1, total):
        scale = math.exp(c * x[t - m] / 2.0) if t - m >= 0 else 1.0
        y[t] = by * y[t - 1] + scale * eps[t]
    assert burn_in > m
    return x[burn_in:], y[burn_in:]


# --------------------------------------------------------------- ground truth

def _gauss_hermite(n_nodes=101):
    """Nodes/weights for E[f(X)], X ~ N(0,1)."""
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    return x, w / math.sqrt(2 * math.pi)


def _te_from_mixture(mu_fn, sd_fn, n_outer=101, n_dense=3001, span=8.0,
                     chunk=256):
    """I(r ; x) where r | x ~ N(mu(x), sd(x)^2) and x ~ N(0,1).

        TE = E_{x, eps} [ log p(r | x) - log p(r) ],   r = mu(x) + sd(x) eps

    Two different discretisations, because the two jobs have opposite needs:

    * the OUTER expectation over (x, eps) is smooth, so Gauss-Hermite with
      ~100 nodes is plenty;
    * the mixture density p(r) = E_x[N(r; mu(x), sd(x))] must RESOLVE its own
      components. The squared system's components are narrow (sd = 0.3) but
      spread over mu in [-0.8, 50], so sparse Gauss-Hermite nodes leave gaps
      between them and understate p(r). A dense uniform x-grid fixes that.

    No grid in r is built at any point: the volatility system's component
    scales span ~10 orders of magnitude, so a uniform r-grid would either
    miss the narrow components or truncate the wide ones.
    """
    xs, ws = _gauss_hermite(n_outer)
    es, we = _gauss_hermite(n_outer)
    # the outer x-nodes must stay inside the dense grid's support, or p(r) is
    # evaluated where the mixture has no components and the clipped log blows
    # up. Beyond +-8 sigma the discarded mass is ~1e-15, so renormalising is
    # exact to well past the precision we need.
    keep = np.abs(xs) <= span
    xs, ws = xs[keep], ws[keep] / ws[keep].sum()
    mus, sds = np.asarray(mu_fn(xs), float), np.asarray(sd_fn(xs), float)

    r = mus[:, None] + sds[:, None] * es[None, :]              # (X, E)
    log_cond = (-0.5 * es[None, :] ** 2 - np.log(sds[:, None])
                - 0.5 * math.log(2 * math.pi))

    # dense trapezoidal grid over x for the mixture density itself
    xd = np.linspace(-span, span, n_dense)
    wd = np.exp(-0.5 * xd ** 2) / math.sqrt(2 * math.pi)
    wd *= (xd[1] - xd[0])
    wd /= wd.sum()                                   # renormalise the tails away
    mud, sdd = np.asarray(mu_fn(xd), float), np.asarray(sd_fn(xd), float)

    flat = r.ravel()
    p_r = np.zeros_like(flat)
    for i in range(0, n_dense, chunk):               # chunked to bound memory
        m, s, w = mud[i:i + chunk], sdd[i:i + chunk], wd[i:i + chunk]
        z = (flat[None, :] - m[:, None]) / s[:, None]
        p_r += (w[:, None] * np.exp(-0.5 * z ** 2)
                / (s[:, None] * math.sqrt(2 * math.pi))).sum(axis=0)

    integrand = log_cond - np.log(np.clip(p_r, 1e-300, None)).reshape(r.shape)
    return float((ws[:, None] * we[None, :] * integrand).sum())


def squared_coupling_ground_truth(k, l, m=SQ_PARAMS["m"], c=SQ_PARAMS["c"],
                                  by=SQ_PARAMS["by"], sigma=SQ_PARAMS["sigma"],
                                  n_nodes=101):
    """Exact TE_{X->Y}(k, l) for the squared-coupling system, in nats.

    Zero for k < m; flat in k above m and flat in l for l >= 1.
    """
    if k < m or l < 1:
        return 0.0
    return max(0.0, _te_from_mixture(
        lambda x: c * (x ** 2 - 1.0),               # r | x is N(mu(x), sigma^2)
        lambda x: np.full_like(x, sigma), n_outer=n_nodes))


def volatility_coupling_ground_truth(k, l, m=VOL_PARAMS["m"], c=VOL_PARAMS["c"],
                                     by=VOL_PARAMS["by"], n_nodes=101):
    """Exact TE_{X->Y}(k, l) for the volatility system, in nats."""
    if k < m or l < 1:
        return 0.0
    return max(0.0, _te_from_mixture(
        lambda x: np.zeros_like(x),                 # r | x is N(0, e^{c x})
        lambda x: np.exp(c * x / 2.0), n_outer=n_nodes))
