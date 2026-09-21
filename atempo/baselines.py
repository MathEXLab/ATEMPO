"""Competing transfer-entropy estimators, behind one interface.

Every estimator here exposes

    estimate(source, target, k=1, l=1, **kwargs) -> float   # TE_{source->target}, nats

matching ``atempo.transfer_entropy``'s signature so benchmark harnesses can
treat TENDE and its competitors interchangeably.

Implemented:
  npeet   k-nearest-neighbour conditional mutual information (Kraskov/Frenzel-
          Pompe), via the NPEET package of Steeg and Galstyan (2013), the
          "Npeet" baseline of the TENDE paper.

  mine    MINE (Belghazi et al. 2018): Donsker-Varadhan neural MI bound. TE is
          taken as I(Y; X,Z) - I(Y; Z), a difference of two separately
          estimated MIs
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
    large numbers, so the errors add rather than cancel.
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
    Y, X, Z = _flat_windows(source, target, k, l)
    return ccmi_from_windows(Y, X, Z, hidden=hidden, epochs=epochs, lr=lr,
                             batch=batch, n_neighbors=n_neighbors, seed=seed)


def ccmi_from_windows(Y, X, Z, hidden=128, epochs=400, lr=1e-3, batch=256,
                      n_neighbors=5, seed=0) -> float:
    """CCMI on windows the CALLER built, rather than windows cut from a pair
    of series.

    Identical arithmetic to `ccmi_estimate` -- it now calls this -- so numbers
    from either path agree exactly
    (`tests/test_tempo.py::TestWindowEntryPoints`).
    """
    import torch
    import torch.nn as nn

    Y = np.asarray(Y, float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    X, Z = np.asarray(X, float), np.asarray(Z, float)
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
    return njee_from_windows(Y, X, Z, bins=bins, hidden=hidden, epochs=epochs,
                             seed=seed)


def njee_from_windows(Y, X, Z, bins: int = 8, hidden=128, epochs=400,
                      seed=0) -> float:
    """NJEE on windows the CALLER built. See `ccmi_from_windows` for why this
    entry point exists; identical arithmetic to `njee_estimate`."""
    Y = np.asarray(Y, float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    yb = _equiprobable_bins(Y[:, :1], bins).ravel()
    XZ = np.concatenate([X, Z], axis=1)
    h_y_z = _njee_cross_entropy(Z, yb, bins, hidden, epochs, seed=seed)
    h_y_xz = _njee_cross_entropy(XZ, yb, bins, hidden, epochs, seed=seed)
    return h_y_z - h_y_xz

def estimate(method: str, source, target, k: int = 1, l: int = 1, **kwargs) -> float:
    """Dispatch to a baseline by name (see ESTIMATORS)."""
    if method not in ESTIMATORS:
        raise ValueError(f"unknown baseline {method!r}; have {sorted(ESTIMATORS)}")
    return ESTIMATORS[method](source, target, k=k, l=l, **kwargs)


# ---------------------------------------------------------------------------
# Liang-Kleeman information flow (Liang, PRE 90, 052150, 2014)
# ---------------------------------------------------------------------------

def _liang_flows(states: np.ndarray, dt: float = 1.0,
                 deriv_step: int = 1) -> np.ndarray:
    """Information flow T_{j->0} into component 0, for every component j.

    Liang's maximum-likelihood estimator for the linear stochastic system
    dx_i/dt = sum_j a_ij x_j + noise. The coefficient matrix is

        a_hat = C^{-1} C_d,    C = cov(x),  C_d[k, i] = cov(x_k, dx_i/dt)

    with dx_i/dt an Euler forward difference, and the flow into i from j is

        T_{j->i} = a_ij * C_ij / C_ii

    At two components this reduces algebraically to the published bivariate
    form (`tests/test_tempo.py::TestNewBaselines::test_liang_reduces_to_bivariate`)

        T_{2->1} = (C11 C12 C2d1 - C12^2 C1d1) / (C11^2 C22 - C11 C12^2)

    so the multivariate path is used throughout rather than special-casing.
    """
    n = len(states) - deriv_step
    x = states[:n]
    dx = (states[deriv_step:deriv_step + n] - x) / (deriv_step * dt)

    xc = x - x.mean(axis=0)
    dxc = dx - dx.mean(axis=0)
    C = xc.T @ xc / max(n - 1, 1)                     # (p, p)
    C_d = xc.T @ dxc / max(n - 1, 1)                  # (p, p), [k, i]

    a_hat = np.linalg.pinv(C) @ C_d                   # a_hat[j, i] = a_ij
    c00 = C[0, 0]
    if abs(c00) < 1e-300:
        return np.zeros(states.shape[1])
    return a_hat[:, 0] * C[0, :] / c00


def liang_estimate(source, target, k: int = 1, l: int = 1, dt: float = 1.0,
                   deriv_step: int = 1, **kwargs) -> float:
    """Liang-Kleeman information flow from source (lagged by k) to target.

    NOT an estimate of transfer entropy, and not comparable to one in level:
    the units are nats per unit TIME, and the quantity is the rate of change of
    the target's marginal entropy with the source's contribution removed. It is
    listed in `NOT_TE_ESTIMAND`, so the accuracy tables omit it rather than
    report a units mismatch as an estimation error. What it is good for here is
    the same thing TE is used for -- the ranking over lags and the direction --
    at O(n) cost in closed form, and it appears in every lag and cost table.

    Accumulated over |T|, not T. The flow is SIGNED -- a negative T means the
    source acts to reduce the target's marginal entropy, which is meaningful
    in the formalism rather than an estimation error -- and Liang's own papers
    report causality strength as |T_{j->i}|. An earlier version of this
    function clipped T at zero to satisfy the shared interface's monotonicity
    assumption; on WEATHER-5K that discarded the negative branch on 17 of 25
    variable pairs, up to 50% of lags on one of them, so the stored profile
    depended on an interface detail rather than on the method. Taking the
    magnitude is both faithful to the source and monotone under accumulation.
    On the synthetic registry the two agree (top-1 0.69 vs 0.70), so this is a
    fidelity change, not a performance one.

    `liang_at_lag` still returns the SIGNED flow -- that is the quantity the
    formalism defines, and `experiments/w5k_negativity.py` needs the sign.
    `marginal_gains` of the accumulated matrix therefore recovers |T| per lag.
    Like `pcmi` it puts a ridge rather than a spike on the delay, so read it
    on `lag_top1_rate`, not `lag_exact_rate`.

    **The l axis is ignored, and the matrix is constant along it.** IF
    conditions on the target's own past by construction (the C_{1,d1} term
    above removes the target's self-influence), which is the l = 1 notion; the
    formalism has no target-history-DEPTH parameter to sweep. Returning the
    same value at every l states that plainly rather than faking a gradient.

    The k axis is the source shifted back k-1 steps, which indexes the profile
    by DELAY on autocorrelated data -- see the table in `liang_at_lag` for why
    that is a data-dependent choice and not an algebraic one.

    **Measured behaviour on the registry** (n=10,000, seed 0): recovers the
    planted delay on the short-delay systems, linear and nonlinear alike
    (`lag_linear_m3`, `lag_nonlin_m3`, both delay 3), and is blind to the
    mean-blind pair as any linear method must be. But it also FAILS
    `lag_linear_m20` -- delay 20, genuinely linear, true TE 0.1116 -- peaking
    at 0.0023 and at the wrong lag, where `var` recovers it exactly. Even
    where it succeeds it does not localize sharply -- it puts a two-lag ridge
    on the delay and which side wins flips with the sample size -- so read it
    as "a delay near here", not as a lag. The
    reason is structural, not tuning: the state here is (target, source) at
    one instant, so there is no target-history depth to condition on and
    nothing that isolates a 20-step-delayed term from the intervening
    autocorrelation. `var` regresses on k source lags and l target lags at
    once and therefore can. So IF is not "var in different clothes" -- for
    lag identification at depth it is strictly weaker.
    """
    return _as_cumulative([abs(liang_at_lag(source, target, j, dt=dt,
                                            deriv_step=deriv_step))
                           for j in range(1, k + 1)])


def liang_at_lag(source, target, k: int = 1, dt: float = 1.0,
                 deriv_step: int = 1) -> float:
    """The information flow at source lag k alone, un-accumulated."""
    src, tgt = np.asarray(source, float), np.asarray(target, float)
    src = src[:, None] if src.ndim == 1 else src
    tgt = tgt[:, None] if tgt.ndim == 1 else tgt
    if len(src) != len(tgt):
        raise ValueError("source and target must have the same length")
    if k >= len(src):
        raise ValueError(f"lag k={k} needs more than {k} samples")

    # shift = k-1, and the reason is empirical rather than derivable: the Euler
    # forward difference straddles TWO source lags, because the increment over
    # [t, t+1] is acted on by the source at both t-d and t+1-d. Which of the
    # two dominates is decided by the TARGET's own autocorrelation, so the lag
    # index is genuinely +-1 ambiguous and the convention depends on the data:
    #
    # and it varies with the DELAY as well, so NO shift convention is right
    # everywhere. Measured at shift=k-1:
    #
    #   pure lag, no target memory   3 -> 4,  7 -> 8,  12 -> 13
    #   AR by=0.4                    3 -> 3,  7 -> 8
    #
    # k-1 is kept because registry top-1 is 0.69 against 0.31 for k -- the
    # better of two imperfect choices, not a correct one. The consequence for
    # reading this estimator is that its lag is good to +-1 and no better;
    # `tests/test_tempo.py::TestLiangLagIndex` asserts the ridge rather than
    # the peak for exactly that reason. This has been "fixed" twice in this
    # file's history, in opposite directions, by generalising from a single
    # delay in a single memory regime. Do not change it without measuring
    # several delays at several AR coefficients.
    shift = k - 1
    tgt_al = tgt[shift:]
    src_al = src[:len(src) - shift] if shift else src
    total = 0.0
    for col in range(tgt_al.shape[1]):                # chain rule over target dims
        states = np.concatenate([tgt_al[:, [col]], src_al], axis=1)
        flows = _liang_flows(states, dt=dt, deriv_step=deriv_step)
        total += float(flows[1:].sum())               # every source component
    return total


# ---------------------------------------------------------------------------
# PCMI: permutation conditional mutual information (Li et al., PRE 84, 021929)
# ---------------------------------------------------------------------------

def _ordinal_symbols(s: np.ndarray, m: int = 3, tau: int = 1) -> np.ndarray:
    """Bandt-Pompe ordinal patterns as integers in [0, m!), BACKWARD looking.

    The symbol at index t encodes the rank order of
    (s[t - (m-1)tau], ..., s[t - tau], s[t]) -- the window ENDING at t, so the
    symbol is a function of the series up to t and nothing later. Forward
    windows would leak the target's future into its own conditioning past and
    corrupt every CMI built from them.

    Undefined for t < (m-1)*tau; those positions are returned as -1 for the
    caller to mask.
    """
    s = np.asarray(s, float).ravel()
    span = (m - 1) * tau
    out = np.full(len(s), -1, dtype=np.int64)
    if len(s) <= span:
        return out
    # windows[t - span] = (s[t-span], ..., s[t])
    windows = np.lib.stride_tricks.sliding_window_view(s, span + 1)[:, ::tau]
    order = np.argsort(windows, axis=1, kind="stable")
    # Lehmer code of the permutation -> a unique integer per ordinal pattern
    code = np.zeros(len(order), dtype=np.int64)
    fact = [1] * m
    for i in range(2, m):
        fact[i] = fact[i - 1] * i
    for i in range(m):
        smaller = (order[:, i + 1:] < order[:, [i]]).sum(axis=1)
        code += smaller * fact[m - 1 - i]
    out[span:] = code
    return out


def _mm_entropy(labels: np.ndarray) -> float:
    """Plug-in Shannon entropy in nats with the Miller-Madow correction.

    The correction (+(K_obs - 1) / 2N) matters here because the symbol
    alphabet grows as (m!)^(1+l): at m=3, l=3 the conditioning alone has 216
    states, so the raw plug-in estimate is badly biased downward on entropies
    and hence upward on the CMI built from them.
    """
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    n = counts.sum()
    p = counts / n
    return float(-(p * np.log(p)).sum() + (len(counts) - 1) / (2.0 * n))


def _join(*cols: np.ndarray) -> np.ndarray:
    """Collapse several integer label columns into one label per row."""
    out = np.zeros(len(cols[0]), dtype=np.int64)
    for c in cols:
        u = np.unique(c)
        out = out * len(u) + np.searchsorted(u, c)
    return out


def _pcmi_at_lag(sym_src, sym_tgt, j: int, l: int) -> float:
    """I(Y_t ; X_{t-j} | Y_{t-1..t-l}) on ordinal symbols, via entropies.

        I(Y;X|Z) = H(Y,Z) + H(X,Z) - H(X,Y,Z) - H(Z)
    """
    lo = max(j, l)
    valid = (sym_src >= 0) & (sym_tgt >= 0)
    n = len(sym_tgt)
    idx = np.arange(lo, n)
    idx = idx[valid[idx] & valid[idx - j] & np.all(
        [valid[idx - d] for d in range(1, l + 1)], axis=0)]
    if len(idx) < 50:
        return float("nan")

    Y = sym_tgt[idx]
    X = sym_src[idx - j]
    Zc = [sym_tgt[idx - d] for d in range(1, l + 1)]
    Z = _join(*Zc)
    return (_mm_entropy(_join(Y, Z)) + _mm_entropy(_join(X, Z))
            - _mm_entropy(_join(X, Y, Z)) - _mm_entropy(Z))


def pcmi_profile(source, target, max_k: int = 6, l: int = 1, m: int = 3,
                 tau: int = 1) -> np.ndarray:
    """Raw per-lag PCMI for source lags 1..max_k — what PCMI actually computes.

    NOT cumulative in k, unlike TE(k, l). Use this to read the profile
    directly; `pcmi_estimate` wraps it into the monotone form the shared
    matrix interface assumes.
    """
    src = np.asarray(source, float)
    tgt = np.asarray(target, float)
    src = src[:, [0]] if src.ndim > 1 else src[:, None]
    tgt = tgt[:, [0]] if tgt.ndim > 1 else tgt[:, None]
    sym_src = _ordinal_symbols(src[:, 0], m, tau)
    sym_tgt = _ordinal_symbols(tgt[:, 0], m, tau)
    return np.array([_pcmi_at_lag(sym_src, sym_tgt, j, l)
                     for j in range(1, max_k + 1)])


def _as_cumulative(profile: np.ndarray) -> float:
    """Cumulative sum of a clipped per-lag profile, evaluated at the last lag.

    The shared matrix interface assumes TE(k, l) is non-decreasing in k and
    reads the delay off `marginal_gains` -- the diff along k. A per-lag method
    is not cumulative, so handing its profile over directly makes
    `detect_lags` diff a bump and return nonsense.

    Cumulative summing is the transform that INVERTS cleanly: the marginal
    gain of the result is exactly the per-lag value the method computed, so
    the shared detection path sees the real profile rather than a proxy. The
    clip at zero keeps the matrix non-decreasing despite the small negative
    values every finite-sample CMI/flow estimate produces, and matches what
    `lag_spectrum` already does to gains internally.
    """
    prof = np.asarray(profile, float)
    prof = np.where(np.isfinite(prof), prof, 0.0)
    if not len(prof):
        return float("nan")
    return float(np.clip(prof, 0.0, None).sum())


def pcmi_estimate(source, target, k: int = 1, l: int = 1, m: int = 3,
                  tau: int = 1, **kwargs) -> float:
    """PCMI on ordinal patterns, accumulated over source lags 1..k.

    The value is the conditional mutual information of the SYMBOL sequences.
    That IS in nats -- log(m!) = 1.79 at m = 3 caps it, which is a ceiling and
    not a change of unit -- and it comes in at or below the analytic TE on
    every registry system (max ratio 0.996), so it is reported in the accuracy
    tables and read as a LOWER bound: the share of the transfer the ordinal
    encoding retains, 24-100% across the suite. It is a rank-based method,
    hence invariant to any monotone transform of either series and insensitive
    to outliers -- a failure profile no other estimator here has. It is in
    `RELATIVE_DETECTION_ONLY` (its magnitude is below the nats floor) but NOT
    in `NOT_TE_ESTIMAND`.

    Returned as a cumulative sum (see `_as_cumulative`) so that
    `marginal_gains` recovers the per-lag PCMI exactly; `pcmi_profile` gives
    those per-lag values directly.

    **Its lag resolution is limited by m.** The ordinal window at source lag j
    spans (m-1)*tau+1 samples, so windows at lags within m of each other
    overlap and share source samples: at m=3 a planted delay of 3 leaves
    PCMI clearly non-zero at lags 1 and 2 as well. The argmax is right, but
    `detect_lags`' threshold rule will return a RUN of lags rather than one,
    which is why this method should be read on `lag_top1_rate` rather than
    `lag_exact_rate`.

    Only the first source and target dimension are used: an ordinal pattern is
    defined for a scalar series, and a joint symbol over d columns would need
    an alphabet of (m!)^d. Multivariate sources are therefore out of scope --
    see MMTT-Bench, where the source is a text embedding.
    """
    return _as_cumulative(pcmi_profile(source, target, max_k=k, l=l, m=m,
                                       tau=tau))


# ---------------------------------------------------------------------------
# DTW: lag from a dynamic-time-warping alignment (Sakoe & Chiba 1978;
# derivative variant of Keogh & Pazzani 2001; lead-lag read-out following
# Stubinger & Walter 2022)
# ---------------------------------------------------------------------------

def _dtw_1d(x) -> np.ndarray:
    """First column, z-scored, float64 and contiguous for the C backend."""
    x = np.asarray(x, np.float64)
    x = x[:, 0] if x.ndim > 1 else x
    return np.ascontiguousarray((x - x.mean()) / (x.std() + 1e-12))


def dtw_profile(source, target, max_k: int = 6, band: int = 64,
                derivative: bool = True) -> np.ndarray:
    """Per-lag profile from ONE alignment: where the warping path sits.

    DTW aligns the two series by warping the time axis; the offset (j - i) of
    each matched pair is a local estimate of how far the target lags the
    source, so the HISTOGRAM of those offsets over lags 1..max_k is a per-lag
    profile whose mode is the detected delay. Returns the fraction of matched
    pairs at each offset, so it sums to at most 1.

    Two choices carry all the accuracy, and both were measured rather than
    assumed (n=10,000, 18 registry systems, 5 seeds, top-1 rate):

    * `derivative=True` differences both series first. This is the decisive
      one: **0.66 -> 0.98**. Raw DTW is biased by exactly +1 lag on six
      systems, deterministically across every seed, because the target's own
      AR(1) level carries memory that drags the alignment forward a step;
      differencing leaves the innovation, which is what the coupling actually
      acts on. The Keogh-Pazzani DDTW derivative scores the same (0.97), so
      the plain difference is used for being simpler.
    * `band` is the Sakoe-Chiba half-width, and it MUST exceed the delay or
      the path cannot physically reach the right offset -- at a band of 5 a
      delay of 20 reads as +0.0, pinned to the diagonal. Same failure as too
      small a `max_k`, same tell: a detected lag at the edge of the grid.

    `band` is deliberately ABSOLUTE rather than a multiple of `max_k`. The
    shared interface calls `estimate(method, src, tgt, k, l)` once per cell
    with k = 1..K, so a band tied to `max_k` would align the series
    differently in every cell and the accumulated matrix would not be one
    coherent object -- `marginal_gains` would not return any method's per-lag
    profile. A fixed band means every cell reads the SAME alignment and only
    the histogram window moves. The default of 64 covers both grids used here
    (K=6 and K=30); raise it for longer delays, at O(n * band) cost.

    The offset convention is verified exactly on a noiseless shift
    (`tests/test_tempo.py::TestDTW::test_offset_convention_is_exact`): for
    `target_t = source_{t-d}` the path offset is d, matching
    `build_te_windows`' rule that lag d means d steps back.
    """
    from dtaidistance import dtw

    a, b = _dtw_1d(source), _dtw_1d(target)
    if derivative:
        a = np.ascontiguousarray(np.diff(a, prepend=a[0]))
        b = np.ascontiguousarray(np.diff(b, prepend=b[0]))
    path = dtw.warping_path(a, b, window=max(4, int(band)), use_c=True)
    off = np.array([j - i for i, j in path])
    n = len(off)
    if not n:
        return np.zeros(max_k)
    return np.array([(off == k).sum() / n for k in range(1, max_k + 1)])


def dtw_estimate(source, target, k: int = 1, l: int = 1, band: int = 64,
                 derivative: bool = True, **kwargs) -> float:
    """DTW alignment-offset mass, accumulated over lags 1..k.

    NOT a transfer entropy and not a bound on one -- the value is a FRACTION
    OF MATCHED PAIRS, dimensionless, so it is in `NOT_TE_ESTIMAND` and the
    accuracy tables omit it. It is here for lag detection alone, which is what
    DTW is used for in the lead-lag literature.

    Accumulated (see `_as_cumulative`) so `marginal_gains` recovers the
    per-lag offset mass exactly; `dtw_profile` gives it directly.

    **It cannot condition on the target's own past, so it has no l axis and
    the matrix is constant along it.** This is a deeper limitation than the
    missing units: DTW matches shapes, so two series driven by a common cause
    align at whatever lag separates them and DTW reports it. Nothing in the
    method separates transfer from a shared driver, which is exactly the job
    the l axis does for TE. Read a DTW lag as "these shapes line up at this
    offset", never as evidence of a directed link.

    Only the first source and target dimension are used: the alignment is
    between two scalar sequences.
    """
    return _as_cumulative(dtw_profile(source, target, max_k=k, band=band,
                                      derivative=derivative))

# Two DIFFERENT properties, which an earlier single `NOT_TE_NATS` set
# conflated. They gate different decisions, and the sets are not the same.
#
# 1. Is the output a transfer entropy at all?
#    `dtw` returns a FRACTION OF MATCHED PAIRS -- dimensionless, not even a
#    bound on TE -- and cannot condition on the target's own past at all.
#    `liang` is an entropy-change RATE -- nats per unit TIME -- so it is not
#    estimating TE even on data where it works perfectly. Its distance from
#    the analytic TE is a units mismatch, not an estimation error, and a
#    column headed "relative error" would imply it had tried and failed.
#    Contrast `var`, which IS an estimator of TE (exact for linear-Gaussian
#    data) and whose 100% error on the mean-blind systems is a real failure
#    worth reporting. So `var` belongs in the accuracy tables and `liang`
#    does not.
#    `pcmi` is NOT in this set: a CMI over discrete symbols is in nats --
#    log(m!) caps its value, it is not a different unit -- and it lands at or
#    below the analytic TE on all 18 registry systems (max ratio 0.996). It
#    is a legitimate LOWER BOUND and belongs in the accuracy tables, read as
#    the share of the transfer the ordinal encoding retains.
NOT_TE_ESTIMAND = frozenset({"liang", "dtw"})

# 2. Is the output on the same SCALE as TE in nats?
#    Neither of these is, so `detect_lags`' absolute floor (0.01 nats) is
#    meaningless for them and silently reads a genuine small-magnitude peak as
#    "no lag detected" -- it cost `liang` 4 systems and `pcmi` 1 before this
#    was fixed. Callers pass `floor=0.0` for these, leaving the relative rule
#    to decide; `experiments/analyze.py` does it.
RELATIVE_DETECTION_ONLY = frozenset({"liang", "pcmi", "dtw"})

ESTIMATORS = {
    "npeet": npeet_estimate,
    "mine": mine_estimate,
    "ccmi": ccmi_estimate,
    "njee": njee_estimate,
    "liang": liang_estimate,
    "pcmi": pcmi_estimate,
    "dtw": dtw_estimate,
}

