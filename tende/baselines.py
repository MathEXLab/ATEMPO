"""Competing transfer-entropy estimators, behind one interface.

Every estimator here exposes

    estimate(source, target, k=1, l=1, **kwargs) -> float   # TE_{source->target}, nats

matching ``tende.transfer_entropy``'s signature so benchmark harnesses can
treat TENDE and its competitors interchangeably.

Implemented:
  var     Gaussian/linear VAR plug-in (Granger). For jointly Gaussian data
          TE = 1/2 log(Var[y_t | y-past] / Var[y_t | y-past, x-past]), i.e. the
          log-ratio of OLS residual variances. Exact for linear systems, so it
          is the strongest possible baseline there; also provides AIC/BIC lag
          selection (``var_select_lag``) — the practitioner's default method
          for identifying a causal delay.
  npeet   k-nearest-neighbour conditional mutual information (Kraskov/Frenzel-
          Pompe), via the NPEET package of Steeg and Galstyan (2013), the
          "Npeet" baseline of the TENDE paper.

TREET and MINE are not wrapped here (TREET needs its own transformer repo;
MINE needs a separate CMI implementation) — see README.
"""

from __future__ import annotations

import numpy as np

from .data import build_te_windows


def _flat_windows(source, target, k, l):
    """(Y, X, Z) as float64 2-D arrays, Y squeezed to 1-D when univariate."""
    Y, X, Z = build_te_windows(source, target, k=k, l=l)
    return np.asarray(Y, float), np.asarray(X, float), np.asarray(Z, float)


# ---------------------------------------------------------------------------
# Linear/Gaussian VAR (Granger) plug-in
# ---------------------------------------------------------------------------

def _residual_var(y: np.ndarray, regressors: np.ndarray | None) -> float:
    """Residual variance of an OLS fit of y on [1, regressors]."""
    n = len(y)
    design = np.ones((n, 1)) if regressors is None or regressors.size == 0 else \
        np.concatenate([np.ones((n, 1)), regressors], axis=1)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = max(n - design.shape[1], 1)
    return float(resid @ resid / dof)


def var_estimate(source, target, k: int = 1, l: int = 1, **kwargs) -> float:
    """Linear-Gaussian TE estimate: half the log-ratio of OLS residual
    variances with and without the source past in the regression."""
    Y, X, Z = _flat_windows(source, target, k, l)
    total = 0.0
    for col in range(Y.shape[1]):  # sum over target dimensions (chain rule)
        y = Y[:, col]
        v_reduced = _residual_var(y, Z)
        v_full = _residual_var(y, np.concatenate([X, Z], axis=1))
        total += 0.5 * np.log(max(v_reduced, 1e-300) / max(v_full, 1e-300))
    return float(total)


def var_select_lag(source, target, max_k: int = 5, l: int = 1,
                   criterion: str = "bic") -> tuple[int, np.ndarray]:
    """Choose the source lag order by AIC/BIC on the full regression — the
    standard practitioner alternative to a TE profile. Returns (best_k,
    scores) with scores[k-1] the criterion at lag k (lower is better)."""
    scores = []
    for k in range(1, max_k + 1):
        Y, X, Z = _flat_windows(source, target, k, l)
        y = Y[:, 0]
        n = len(y)
        v = _residual_var(y, np.concatenate([X, Z], axis=1))
        n_par = X.shape[1] + Z.shape[1] + 1
        ll = -0.5 * n * (np.log(2 * np.pi * v) + 1.0)
        penalty = np.log(n) * n_par if criterion == "bic" else 2.0 * n_par
        scores.append(penalty - 2.0 * ll)
    scores = np.array(scores)
    return int(np.argmin(scores)) + 1, scores


def ols_select_lags(source, target, max_k: int = 6, l: int = 3,
                    alpha: float = 0.05) -> tuple[list[int], np.ndarray]:
    """Select the causal source lags by t-tests in ONE least-squares fit.

    Regress the target on a constant, its own l lags, and EVERY source lag
    1..max_k at once, then keep the lags whose coefficient is significant
    under a Bonferroni correction over all source coefficients tested.

    This is the strongest cheap baseline for lag identification, and a
    deliberately harder one than `var_select_lag` (which picks a lag ORDER by
    BIC) or than running `detect_lags` over a VAR TE matrix: it sees all lags
    simultaneously, so a genuine delay is not masked by the ones before it,
    and with multivariate series it takes the most significant source and
    target dimension for each lag.

    It recovers the planted delay on every mean-coupled system in the
    registry, which is why the mean-blind systems (`lag_sq_m20`,
    `lag_vol_m20`) exist — see SUMMARY §5.2. Returns (lags, per_lag_max_|t|).
    """
    from scipy import stats

    Y, X, Z = _flat_windows(source, target, max_k, l)
    n, n_src = len(Y), X.shape[1] // max_k
    design = np.concatenate([np.ones((n, 1)), Z, X], axis=1)
    n_nuis = 1 + Z.shape[1]                       # constant + target's own past
    xtx_inv = np.linalg.pinv(design.T @ design)
    dof = max(n - design.shape[1], 1)

    tmax = np.zeros((Y.shape[1], max_k * n_src))
    for col in range(Y.shape[1]):                 # strongest target dimension
        beta, *_ = np.linalg.lstsq(design, Y[:, col], rcond=None)
        resid = Y[:, col] - design @ beta
        se = np.sqrt(resid @ resid / dof * np.diag(xtx_inv))
        tmax[col] = np.abs(beta[n_nuis:] / np.maximum(se[n_nuis:], 1e-300))

    # lag-major layout: lag j owns columns [(j-1)*n_src : j*n_src]
    per_lag = tmax.max(axis=0).reshape(max_k, n_src).max(axis=1)
    n_tests = max_k * n_src * Y.shape[1]
    crit = stats.t.ppf(1.0 - alpha / (2.0 * n_tests), dof)
    return [int(j) + 1 for j in np.flatnonzero(per_lag > crit)], per_lag


# ---------------------------------------------------------------------------
# NPEET: kNN conditional mutual information
# ---------------------------------------------------------------------------

def npeet_estimate(source, target, k: int = 1, l: int = 1,
                   n_neighbors: int = 3, **kwargs) -> float:
    """kNN CMI I(Y; X | Z) in nats (NPEET's cmi uses base 2 by default)."""
    from npeet import entropy_estimators as ee

    Y, X, Z = _flat_windows(source, target, k, l)
    bits = ee.cmi(Y.tolist(), X.tolist(), Z.tolist(), k=n_neighbors)
    return float(bits) * np.log(2.0)



ESTIMATORS = {
    "var": var_estimate,
    "npeet": npeet_estimate
}


def estimate(method: str, source, target, k: int = 1, l: int = 1, **kwargs) -> float:
    """Dispatch to a baseline by name (see ESTIMATORS)."""
    if method not in ESTIMATORS:
        raise ValueError(f"unknown baseline {method!r}; have {sorted(ESTIMATORS)}")
    return ESTIMATORS[method](source, target, k=k, l=l, **kwargs)
