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
  agm     AGM-TE (Kornai et al., 2025): two competing neural probabilistic
          forecasters, TE from their negative log-likelihood difference.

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


# ---------------------------------------------------------------------------
# AGM-TE
# ---------------------------------------------------------------------------

def agm_estimate(source, target, k: int = 1, l: int = 1,
                 epochs: int = 1000, hidden_size: int = 16, num_layers: int = 2,
                 lr: float = 0.01, device: str | None = None, **kwargs) -> float:
    """AGM-TE with the demo's default model/training parameters.

    Note AGM's public API conditions on a single lag of the target's past, so
    k and l are accepted for interface compatibility but only k = l = 1 is
    faithful; other values fall back to AGM's own internal windowing.
    """
    import contextlib
    import io
    import os

    import torch
    from agm_te.dataset import DataSet
    from agm_te.estimate import agm_estimate_TE

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    src = np.asarray(source, float)
    tgt = np.asarray(target, float)
    src = src[:, None] if src.ndim == 1 else src
    tgt = tgt[:, None] if tgt.ndim == 1 else tgt

    data = DataSet({"X": [src], "Y": [tgt]})
    model_params = dict(
        obs_model_type="gaussian", dyn_model_type="MLPTanh",
        hidden_size=hidden_size, num_layers=num_layers,
        compute_device=torch.device(device),
    )
    train_params = dict(batch_size=1, epochs=epochs, optimize="sgd",
                        learning_rate=lr)
    # AGM prints a progress line per epoch; keep benchmark logs readable
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, te = agm_estimate_TE(data, model_params, train_params,
                                   var_from="X", var_to="Y")
    return float(te)


ESTIMATORS = {
    "var": var_estimate,
    "npeet": npeet_estimate,
    "agm": agm_estimate,
}


def estimate(method: str, source, target, k: int = 1, l: int = 1, **kwargs) -> float:
    """Dispatch to a baseline by name (see ESTIMATORS)."""
    if method not in ESTIMATORS:
        raise ValueError(f"unknown baseline {method!r}; have {sorted(ESTIMATORS)}")
    return ESTIMATORS[method](source, target, k=k, l=l, **kwargs)
