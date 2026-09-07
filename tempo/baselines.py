"""Competing transfer-entropy estimators, behind one interface.

Every estimator here exposes

    estimate(source, target, k=1, l=1, **kwargs) -> float   # TE_{source->target}, nats

matching ``tempo.transfer_entropy``'s signature so benchmark harnesses can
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

  mine    MINE (Belghazi et al. 2018): Donsker-Varadhan neural MI bound. TE is
          taken as I(Y; X,Z) - I(Y; Z), a difference of two separately
          estimated MIs -- the decomposition CCMI was designed to avoid.
  ccmi    CCMI (Mukherjee et al. 2019): a classifier separates the joint from
          the conditional product p(x|z)p(y|z)p(z), built by swapping x between
          nearest neighbours in Z, and the DV functional of its logit gives the
          CMI directly. Reimplemented here: the authors' code is TensorFlow 1.x
          (`tensorflow.contrib`), which does not run on Python 3.12.

  njee    NJEE (Shalev et al.): entropy as a neural classifier's held-out
          cross-entropy on discretised data. TE = H(Y|Z) - H(Y|X,Z), so only
          two classifiers are needed rather than the full autoregressive chain.

TREET and C-MI-GAN are NOT wrapped. C-MI-GAN is also TF1-era; TREET needs
its own transformer training harness (torch 2.0.1 + wandb).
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






# ---------------------------------------------------------------------------
# MINE: Mutual Information Neural Estimation (Belghazi et al., ICML 2018)
# ---------------------------------------------------------------------------

def _mine_mi(A, B, hidden=128, epochs=400, lr=1e-3, batch=256, seed=0,
             device=None):
    """Donsker-Varadhan lower bound on I(A; B), maximised over an MLP critic.

        I(A;B) >= E_p(a,b)[T(a,b)] - log E_p(a)p(b)[e^{T(a,b)}]

    Marginal samples come from shuffling B within the batch. The DV bound's
    log-mean-exp term is high-variance and biased at finite batch size, which is
    why MINE is known to under-report on high-MI problems; we report the value
    at the final epoch rather than the max over epochs, since taking the max
    over a noisy training curve is upward-biased.
    """
    import torch
    import torch.nn as nn

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    A = torch.as_tensor(np.asarray(A, np.float32), device=dev)
    B = torch.as_tensor(np.asarray(B, np.float32), device=dev)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    n = len(A)

    T = nn.Sequential(nn.Linear(A.shape[1] + B.shape[1], hidden), nn.ReLU(),
                      nn.Linear(hidden, hidden), nn.ReLU(),
                      nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.Adam(T.parameters(), lr=lr)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        idx = torch.randperm(n, generator=g)[:batch].to(dev)
        a, b = A[idx], B[idx]
        b_shuf = b[torch.randperm(len(b), generator=g).to(dev)]
        joint = T(torch.cat([a, b], 1)).mean()
        marg = torch.logsumexp(T(torch.cat([a, b_shuf], 1)).squeeze(1), 0) \
            - np.log(len(b))
        loss = -(joint - marg)
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():                       # full-sample evaluation
        b_shuf = B[torch.randperm(n, generator=g).to(dev)]
        joint = T(torch.cat([A, B], 1)).mean()
        marg = torch.logsumexp(T(torch.cat([A, b_shuf], 1)).squeeze(1), 0) \
            - np.log(n)
        return float((joint - marg).item())


def mine_estimate(source, target, k: int = 1, l: int = 1, **kwargs) -> float:
    """TE via MINE, as the difference of two mutual informations.

        TE = I(Y; X, Z) - I(Y; Z)

    This is how MINE is applied to a CONDITIONAL quantity, and it is also its
    known weakness: a difference of two separately-estimated, individually
    large numbers, so the errors add rather than cancel. CCMI (below) exists
    precisely to avoid this decomposition.
    """
    Y, X, Z = _flat_windows(source, target, k, l)
    XZ = np.concatenate([X, Z], axis=1)
    return _mine_mi(Y, XZ, **kwargs) - _mine_mi(Y, Z, **kwargs)


# ---------------------------------------------------------------------------
# CCMI: Classifier-based Conditional Mutual Information (Mukherjee et al. 2019)
# ---------------------------------------------------------------------------

def _knn_conditional_permutation(X, Z, n_neighbors=5, seed=0):
    """Sample from p(x|z)p(y|z)p(z) by swapping x between z-neighbours.

    For each i, replace x_i with x_j where z_j is among i's nearest neighbours
    in Z. That breaks the X-Y dependence while PRESERVING the dependence of
    each on Z -- which is exactly the null that conditional MI tests against.
    A plain global shuffle would destroy the X-Z relationship too and inflate
    the estimate.
    """
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=min(n_neighbors + 1, len(Z))).fit(Z)
    _, idx = nn.kneighbors(Z)
    pick = np.array([rng.choice(row[1:]) if len(row) > 1 else row[0]
                     for row in idx])
    return X[pick]


def ccmi_estimate(source, target, k: int = 1, l: int = 1, hidden=128,
                  epochs=400, lr=1e-3, batch=256, n_neighbors=5, seed=0,
                  **kwargs) -> float:
    """TE = I(Y; X | Z) estimated directly by a classifier.

    Trains a binary classifier to separate the joint p(x,y,z) from the
    conditional-product p(x|z)p(y|z)p(z), the latter built by swapping x
    between nearest neighbours in Z. The classifier's logit is a pointwise
    log-density-ratio estimate, and the Donsker-Varadhan functional applied to
    it gives the CMI directly -- no difference of two large MIs, which is the
    stated advantage over MINE.
    """
    import torch
    import torch.nn as nn

    Y, X, Z = _flat_windows(source, target, k, l)
    X_perm = _knn_conditional_permutation(X, Z, n_neighbors, seed)
    joint = np.concatenate([Y, X, Z], axis=1).astype(np.float32)
    prod = np.concatenate([Y, X_perm, Z], axis=1).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    J = torch.as_tensor(joint, device=dev)
    P = torch.as_tensor(prod, device=dev)
    net = nn.Sequential(nn.Linear(J.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(J)
    for _ in range(epochs):
        i = torch.randperm(n, generator=g)[:batch].to(dev)
        logits = torch.cat([net(J[i]), net(P[i])], 0).squeeze(1)
        labels = torch.cat([torch.ones(len(i)), torch.zeros(len(i))]).to(dev)
        loss = bce(logits, labels)
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():                       # DV functional on the logits
        tj = net(J).squeeze(1)
        tp = net(P).squeeze(1)
        return float((tj.mean() - (torch.logsumexp(tp, 0) - np.log(n))).item())


# ---------------------------------------------------------------------------
# NJEE: Neural Joint Entropy Estimation (Shalev, Painsky & Ben-Gal)
# ---------------------------------------------------------------------------

def _equiprobable_bins(a, bins):
    """Discretise each column into `bins` equiprobable levels (NJEE's scheme)."""
    a = np.asarray(a, float)
    a = a[:, None] if a.ndim == 1 else a
    out = np.zeros(a.shape, dtype=np.int64)
    for d in range(a.shape[1]):
        cut = [c[-1] for c in np.array_split(np.sort(a[:, d]), bins)[:-1]]
        out[:, d] = np.digitize(a[:, d], cut, right=True)
    return out


def _njee_cross_entropy(inputs, labels, n_classes, hidden=128, epochs=400,
                        lr=1e-3, batch=256, seed=0, val_frac=0.2):
    """H(labels | inputs), estimated as a classifier's cross-entropy in nats.

    This is NJEE's core device: a neural classifier's held-out cross-entropy
    upper-bounds the conditional entropy, and approaches it as the classifier
    approaches the true conditional. Evaluated on a HELD-OUT split -- in-sample
    cross-entropy underestimates the entropy and would inflate every TE built
    from it (the §4.5 failure mode).
    """
    import torch
    import torch.nn as nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    X = torch.as_tensor(np.asarray(inputs, np.float32), device=dev)
    y = torch.as_tensor(np.asarray(labels, np.int64).ravel(), device=dev)
    n_tr = int((1 - val_frac) * len(X))
    Xtr, ytr, Xva, yva = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]

    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, n_classes)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        i = torch.randperm(len(Xtr), generator=g)[:batch].to(dev)
        loss = ce(net(Xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float(ce(net(Xva), yva).item())          # nats, held out


def njee_estimate(source, target, k: int = 1, l: int = 1, bins: int = 8,
                  hidden=128, epochs=400, seed=0, **kwargs) -> float:
    """TE = H(Y | Z) - H(Y | X, Z), each term a classifier cross-entropy.

    The target is discretised into `bins` equiprobable levels so entropy becomes
    a classification loss; the conditioning variables stay continuous, which is
    allowed since only the LABEL needs to be discrete.

    Discretisation biases each entropy term, but TE is their DIFFERENCE and both
    share the same label alphabet, so the leading bias cancels -- the same
    reason NJEE reports mutual information rather than raw entropies. Only the
    first target dimension is discretised; for multivariate targets this is a
    lower bound on the true TE.
    """
    Y, X, Z = _flat_windows(source, target, k, l)
    yb = _equiprobable_bins(Y[:, :1], bins).ravel()
    XZ = np.concatenate([X, Z], axis=1)
    h_y_z = _njee_cross_entropy(Z, yb, bins, hidden, epochs, seed=seed)
    h_y_xz = _njee_cross_entropy(XZ, yb, bins, hidden, epochs, seed=seed)
    return h_y_z - h_y_xz


ESTIMATORS = {
    "var": var_estimate,
    "npeet": npeet_estimate,
    "mine": mine_estimate,
    "ccmi": ccmi_estimate,
    "njee": njee_estimate,
}


def estimate(method: str, source, target, k: int = 1, l: int = 1, **kwargs) -> float:
    """Dispatch to a baseline by name (see ESTIMATORS)."""
    if method not in ESTIMATORS:
        raise ValueError(f"unknown baseline {method!r}; have {sorted(ESTIMATORS)}")
    return ESTIMATORS[method](source, target, k=k, l=l, **kwargs)
