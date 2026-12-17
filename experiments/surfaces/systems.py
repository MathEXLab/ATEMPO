"""Systems for the surface inventory, one builder per name.

Every builder returns a dict with
    src      (T, Dx) source series        tgt    (T,) target series
    delay    (T,) planted delay per sample (float; NaN where undefined / not planted)
    gt_fn    (k, l) -> TE in nats for a *stationary* system, or None
    gt_by_delay  {delay_value: (k, l) -> TE} for time-varying systems, or None
    extra_gt {name: (k, l) -> TE} further exact quantities (per-source TE ...)
    meta     json-able description of the generator

Direction is always TE_{src -> tgt}. Nothing here edits atempo_datasets; the
paper's systems are imported from the paper's own builders so the realisations
are bit-identical to the published runs.
"""
from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
from scipy import linalg, special, stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SD = math.sqrt(0.2)          # the AGM / paper innovation sd
BX, BY, C = 0.8, 0.4, 0.5    # target AR, source AR, coupling of the paper's linear systems


# ----------------------------------------------------------------- generic linear VAR
def simulate_var(A: dict, sd, n: int, seed: int, burn: int = 1000, innov: str = "gauss",
                 mix=(0.4, 0.2)):
    """v_t = sum_m A[m] v_{t-m} + diag(sd) e_t with unit-variance innovations.
    innov: gauss | t3 (Student t, 3 dof) | mix (symmetric two-Gaussian mixture, target only).
    Returns V (n, d)."""
    d = len(sd)
    M = max(A)
    total = n + burn
    rng = np.random.default_rng(seed)
    if innov == "gauss":
        E = rng.normal(size=(total, d))
    elif innov == "t3":
        E = rng.standard_t(3, size=(total, d)) / math.sqrt(3.0)
    elif innov == "mix":
        E = rng.normal(size=(total, d))
        mu, s = mix                       # component means +-mu, sd s; variance mu^2 + s^2
        sign = rng.choice([-1.0, 1.0], size=total)
        E[:, 0] = sign * mu + s * rng.normal(size=total)
        E[:, 0] /= math.sqrt(mu**2 + s**2)
    else:
        raise ValueError(innov)
    E = E * np.asarray(sd)[None, :]
    V = np.zeros((total, d))
    Ams = sorted(A.items())
    for t in range(M, total):
        acc = E[t].copy()
        for m, Am in Ams:
            acc += Am @ V[t - m]
        V[t] = acc
    return V[burn:]


def var_te(A: dict, sd, target: int, sources, k: int, l: int) -> float:
    """Exact TE_{sources -> target}(k, l) of a stationary Gaussian VAR, from the
    companion-form stationary covariance (discrete Lyapunov equation)."""
    sd = np.asarray(sd, float)
    d = len(sd)
    H = max(max(A), k, l) + 1
    F = np.zeros((d * H, d * H))
    for m, Am in A.items():
        F[:d, (m - 1) * d:m * d] = Am
    F[d:, :-d] = np.eye(d * (H - 1))
    Q = np.zeros_like(F)
    Q[:d, :d] = np.diag(sd**2)
    S = linalg.solve_discrete_lyapunov(F, Q)

    def cvar(cond):
        cond = list(cond)
        syy = S[target, target]
        if not cond:
            return syy
        syc = S[target, cond]
        scc = S[np.ix_(cond, cond)]
        return syy - syc @ linalg.solve(scc, syc, assume_a="pos")

    cz = [h * d + target for h in range(1, l + 1)]
    cx = [h * d + s for h in range(1, k + 1) for s in sources]
    return float(0.5 * math.log(cvar(cz) / cvar(cz + cx)))


def _lin_A(bx, by, couplings: dict, n_src: int = 1, causal=None, src_block=None):
    """A for [target, s_1..s_S]: target AR bx, sources AR by (or a full block),
    couplings {lag: coef} from source `causal` (default 0) into the target."""
    d = 1 + n_src
    A = {1: np.zeros((d, d))}
    A[1][0, 0] = bx
    if src_block is None:
        A[1][1:, 1:] = by * np.eye(n_src)
    else:
        A[1][1:, 1:] = src_block
    for m, c in couplings.items():
        A.setdefault(m, np.zeros((d, d)))
        A[m][0, 1 + (0 if causal is None else causal)] += c
    return A


def _gt_fn_var(A, sd, sources=(1,)):
    return lambda k, l: var_te(A, sd, 0, list(sources), k, l)


def _tv_linear(n, seed, delay_fn, bx=BX, by=BY, c=C, sd=SD, burn=1000):
    """Linear system whose coupling delay m(t) (float allowed: linear interpolation
    between the bracketing integer lags) varies with the sample index."""
    rng = np.random.default_rng(seed)
    total = n + burn
    ex, ey = rng.normal(0, sd, total), rng.normal(0, sd, total)
    x, y = np.zeros(total), np.zeros(total)
    delay = np.array([delay_fn(max(0, t - burn) / max(n - 1, 1)) for t in range(total)], float)
    for t in range(1, total):
        y[t] = by * y[t - 1] + ey[t]
        m = delay[t]
        i, a = int(math.floor(m)), m - math.floor(m)
        drive = 0.0
        if t - i >= 0:
            drive += (1 - a) * y[t - i]
        if a > 0 and t - i - 1 >= 0:
            drive += a * y[t - i - 1]
        x[t] = bx * x[t - 1] + c * drive + ex[t]
    return y[burn:], x[burn:], delay[burn:]


def _gt_by_delay_linear(delays, bx=BX, by=BY, c=C, sd=SD):
    out = {}
    for m in delays:
        i, a = int(math.floor(m)), m - math.floor(m)
        coup = {i: (1 - a) * c} if a == 0 else {i: (1 - a) * c, i + 1: a * c}
        coup = {kk: v for kk, v in coup.items() if v != 0}
        out[float(m)] = _gt_fn_var(_lin_A(bx, by, coup), [sd, sd])
    return out


# ----------------------------------------------------------------- numeric 1-D TE (white driver)
def _entropy_1d(f, dx):
    f = np.clip(f, 1e-300, None)
    return float(-np.sum(f * np.log(f)) * dx)


def white_driver_te(c, f_e, f_s, half_width=30.0, n_grid=2**15):
    """TE once the coupling lag is visible for  y_t = (own AR) + c s_{t-m} + e_t,
    s white: h(e + c s) - h(e) by numerical convolution of the two densities."""
    x = np.linspace(-half_width, half_width, n_grid)
    dx = x[1] - x[0]
    fe = f_e(x)
    fcs = f_s(x / c) / abs(c)
    conv = np.convolve(fe, fcs) * dx                 # on a grid of length 2n-1, same dx
    return _entropy_1d(conv, dx) - _entropy_1d(fe, dx)


def sparse_driver_te(c, p0, scale, f_e_sd, signed=True, half_width=40.0, n_grid=2**16 + 1):
    """TE once the coupling lag is visible for  y_t = (own AR) + c s_{t-m} + e_t  when the source is
    REGULARLY ZERO:  s = 0 with probability p0, otherwise  s = scale * g  (signed: g ~ N(0,1);
    positive: g = |N(0,1)|).  h(e + c s) - h(e), with the atom at zero leaving e untouched, so
        f(e + c s) = p0 N(0, sd^2) + (1 - p0) f_on,
    f_on = N(0, sd^2 + c^2 scale^2) (signed) or the skew normal with omega = sqrt(sd^2 + c^2 scale^2),
    alpha = c scale / sd (positive: half-normal plus normal)."""
    x = np.linspace(-half_width, half_width, n_grid)
    dx = x[1] - x[0]
    sd = f_e_sd
    omega = math.sqrt(sd**2 + (c * scale) ** 2)
    if signed:
        f_on = stats.norm.pdf(x, scale=omega)
    else:
        f_on = stats.skewnorm.pdf(x, a=c * scale / sd, scale=omega)
    f = p0 * stats.norm.pdf(x, scale=sd) + (1 - p0) * f_on
    return _entropy_1d(f, dx) - 0.5 * math.log(2 * math.pi * math.e * sd**2)


def _pdf_t3(sd):
    scale = sd / math.sqrt(3.0)
    return lambda x: stats.t.pdf(x, df=3, scale=scale)


def _pdf_norm(sd):
    return lambda x: stats.norm.pdf(x, scale=sd)


def _pdf_mix(mu, s, sd_total):
    r = sd_total / math.sqrt(mu**2 + s**2)
    return lambda x: 0.5 * (stats.norm.pdf(x, -mu * r, s * r) + stats.norm.pdf(x, mu * r, s * r))


def product_te(c, sigma, visible: str):
    """y_t = b y_{t-1} + c u_{t-2} v_{t-5} + sigma eps; u, v, eps iid N(0,1).
    visible: 'none' | 'u' | 'both'  (which factors the k-window reveals).
    r = y_t - b y_{t-1} = c u v + sigma eps;  h(r | u, v) = h(sigma eps)."""
    if visible == "none":
        return 0.0
    x = np.linspace(-40, 40, 2**16)
    dx = x[1] - x[0]
    # density of c u v:  (1/(pi c)) K0(|x|/c)   (product of two standard normals)
    ax = np.maximum(np.abs(x), 1e-9)
    f_uv = special.k0(ax / c) / (math.pi * c)
    f_r = np.convolve(f_uv, stats.norm.pdf(x, scale=sigma)) * dx
    h_r = _entropy_1d(f_r, dx)
    h_cond_both = 0.5 * math.log(2 * math.pi * math.e * sigma**2)
    if visible == "both":
        return h_r - h_cond_both
    # only u visible: r | u ~ N(0, c^2 u^2 + sigma^2), expectation over u by Gauss-Hermite
    nodes, weights = np.polynomial.hermite_e.hermegauss(201)
    h_cond_u = float(np.sum(weights * 0.5 * np.log(2 * math.pi * math.e * (c**2 * nodes**2 + sigma**2)))
                     / weights.sum())
    return h_r - h_cond_u


# ----------------------------------------------------------------- builders
def _paper_tv(name, n, seed):
    """The paper's five time-varying systems, from the paper's own builders (N = 8000)."""
    from experiments.window_breakdown import build, N as WB_N
    assert n in (None, WB_N), f"paper system {name} is defined at N={WB_N}"
    src, tgt = build(seed, name)
    T = len(src)
    if name in ("switch", "switch_sq", "switch_sq_wk"):
        delay = np.where(np.arange(T) < T // 2, 2.0, 5.0)
    elif name == "drift":
        delay = np.round(2 + 3 * np.arange(T) / (T - 1)).astype(float)
    else:
        delay = np.full(T, 3.0)
    meta = dict(family="paper_tv", builder="experiments.window_breakdown.build", N=T)
    if name in ("switch", "drift", "null"):
        gbd = _gt_by_delay_linear(np.unique(delay))
    else:
        from atempo_datasets.meanblind import squared_coupling_ground_truth as sq_gt
        c_sq = 0.80 if name == "switch_sq" else 0.1191
        params = inspect.signature(sq_gt).parameters
        kw = {k_: v for k_, v in dict(c=c_sq, by=0.5, sigma=0.3).items() if k_ in params}
        gbd = {float(m): (lambda k, l, m=m: float(sq_gt(k, l, m=int(m), **kw))) for m in (2.0, 5.0)}
        meta.update(c=c_sq, by=0.5, sigma=0.3)
    return dict(src=src, tgt=tgt, delay=delay, gt_fn=None, gt_by_delay=gbd, extra_gt={}, meta=meta)


def _registry(name, n, seed):
    from atempo_datasets.registry import REGISTRY, get_system
    src, tgt, gt, lags = get_system(name, n=n, seed=seed)
    s = REGISTRY[name]
    delay = np.full(len(tgt), float(lags[0]) if len(lags) == 1 else np.nan)
    return dict(src=src, tgt=tgt, delay=delay, gt_fn=(lambda k, l: float(gt(k, l))), gt_by_delay=None,
                extra_gt={}, meta=dict(family="registry", description=s.description,
                                       true_lags=list(lags), causal_source_col=s.causal_source_col))


def _lin_tv(delay_fn, n, seed, label, **kw):
    src, tgt, delay = _tv_linear(n, seed, delay_fn, **kw)
    grid = np.unique(np.round(delay, 3))
    if len(grid) > 64:                                  # continuous drift: tabulate on a 0.05 grid
        grid = np.unique(np.round(delay / 0.05) * 0.05)
    return dict(src=src, tgt=tgt, delay=delay, gt_fn=None, gt_by_delay=_gt_by_delay_linear(grid, **kw),
                extra_gt={}, meta=dict(family="linear_tv", label=label, bx=BX, by=BY, c=C, sd=SD, **kw))


def _stationary_var(n, seed, A, sd, sources, innov="gauss", label="", **meta):
    V = simulate_var(A, sd, n, seed, innov=innov)
    src, tgt = V[:, 1:], V[:, 0]
    lags = sorted(m for m, Am in A.items() if np.any(Am[0, 1:] != 0))
    delay = np.full(n, float(lags[0]) if len(lags) == 1 else np.nan)
    gt_fn = _gt_fn_var(A, sd, sources) if innov == "gauss" else None
    extra = {}
    if innov == "gauss" and len(sources) > 1:
        for s in sources:
            extra[f"source_{s - 1}"] = _gt_fn_var(A, sd, [s])
    return dict(src=src, tgt=tgt, delay=delay, gt_fn=gt_fn, gt_by_delay=None, extra_gt=extra,
                meta=dict(family="stationary_var", label=label, innov=innov, coupling_lags=lags,
                          A={str(m): Am.tolist() for m, Am in A.items()}, sd=list(map(float, sd)), **meta))


def _two_sources(n, seed, corr=False):
    n_src = 5
    block = 0.4 * np.eye(n_src) if not corr else 0.3 * np.eye(n_src) + 0.1 * (1 - np.eye(n_src))
    A = _lin_A(BX, BY, {}, n_src=n_src, src_block=block)
    A.setdefault(2, np.zeros((6, 6)))[0, 1] = C      # source 0 at lag 2
    A.setdefault(5, np.zeros((6, 6)))[0, 2] = C      # source 1 at lag 5
    return _stationary_var(n, seed, A, [SD] * 6, sources=[1, 2, 3, 4, 5],
                           label="corr_sources" if corr else "two_sources", causal_cols=[0, 1])


def _product(n, seed, c=0.5, sigma=0.3, b=0.5, burn=1000):
    rng = np.random.default_rng(seed)
    total = n + burn
    U = rng.normal(size=(total, 2))
    eps = rng.normal(size=total)
    y = np.zeros(total)
    for t in range(5, total):
        y[t] = b * y[t - 1] + c * U[t - 2, 0] * U[t - 5, 1] + sigma * eps[t]
    te_u = product_te(c, sigma, "u")
    te_both = product_te(c, sigma, "both")

    def gt(k, l):
        if l < 1 or k < 2:
            return 0.0
        return te_both if k >= 5 else te_u
    return dict(src=U[burn:], tgt=y[burn:], delay=np.full(n, np.nan), gt_fn=gt, gt_by_delay=None,
                extra_gt={}, meta=dict(family="product", c=c, sigma=sigma, b=b, lags=[2, 5],
                                       note="TE(k) steps at k=2 (u visible) and k=5 (u and v)"))


def _nongauss(n, seed, innov):
    A = _lin_A(BX, 0.0, {3: C})
    out = _stationary_var(n, seed, A, [SD, SD], sources=[1], innov=innov, label=f"lin_{innov}_m3")
    if innov == "t3":
        te = white_driver_te(C, _pdf_t3(SD), _pdf_t3(SD))
    else:
        te = white_driver_te(C, _pdf_mix(0.4, 0.2, SD), _pdf_norm(SD))
    out["gt_fn"] = lambda k, l: te if (k >= 3 and l >= 1) else 0.0
    out["meta"]["gaussian_reference_te"] = 0.5 * math.log(1 + (C * SD) ** 2 / SD**2)
    return out


def _sparse(n, seed, p0, signed=True, m=3, by=BY, c=C, sd=SD, burn=1000):
    """A source that is EXACTLY ZERO a fraction p0 of the time:  s_t = B_t g_t,  B_t ~ Bernoulli(1 - p0),
    scaled to unit variance;  y_t = by y_{t-1} + c s_{t-m} + sd e_t.  The test of the mask encoding: the
    amortised loader zeroes masked lags, so a network told only "source present" cannot tell a masked
    s_{t-m} from an observed zero.  `signed` zeros sit at the fill value after standardisation (mean 0);
    positive-only sources have mean > 0, so their zeros are moved off the fill value by standardisation."""
    r = np.random.default_rng(seed)
    tot = n + burn
    g = r.normal(size=tot)
    if not signed:
        g = np.abs(g)
    on = r.random(tot) >= p0
    raw = np.where(on, g, 0.0)
    if signed:
        scale = 1.0 / math.sqrt(1 - p0)                       # Var = (1 - p0) scale^2 = 1
    else:
        mu1 = math.sqrt(2 / math.pi)                          # E|g|, E g^2 = 1
        scale = 1.0 / math.sqrt((1 - p0) - ((1 - p0) * mu1) ** 2)
    s_ = scale * raw
    e = r.normal(0.0, sd, tot)
    y = np.zeros(tot)
    for tt in range(1, tot):
        y[tt] = by * y[tt - 1] + (c * s_[tt - m] if tt >= m else 0.0) + e[tt]
    te = sparse_driver_te(c, p0, scale, sd, signed=signed)
    gt_fn = lambda k, l, te=te, m=m: te if (k >= m and l >= 1) else 0.0
    return dict(src=s_[burn:], tgt=y[burn:], delay=np.full(n, float(m)), gt_fn=gt_fn, gt_by_delay=None,
                extra_gt={}, meta=dict(family="sparse_source", p_zero=p0, signed=signed, lag=m, by=by, c=c, sd=sd,
                                       scale=scale, frac_zero=float((raw[burn:] == 0).mean()),
                                       dense_reference_te=0.5 * math.log(1 + (c / sd) ** 2)))


def build(name: str, n: int | None, seed: int) -> dict:
    """Dispatch by name. See NAMES for the inventory."""
    if name.startswith("reg:"):
        return _registry(name[4:], n or 10_000, seed)
    if name in ("switch", "switch_sq", "switch_sq_wk", "drift", "null"):
        return _paper_tv(name, n, seed)
    # --- linear time-varying family (E7, E2b)
    if name.startswith("drift_lin"):            # 2 -> 5 linearly, rounded to an integer lag
        return _lin_tv(lambda f: float(round(2 + 3 * f)), n, seed, name)
    if name == "drift_2to8":
        return _lin_tv(lambda f: float(round(2 + 6 * f)), n, seed, name)
    if name == "drift_sin":                     # 3.5 +- 1.5, two periods, integer lags
        return _lin_tv(lambda f: float(round(3.5 + 1.5 * math.sin(2 * math.pi * 2 * f))), n, seed, name)
    if name == "drift_frac":                    # continuous 2 -> 5 (fractional delay)
        return _lin_tv(lambda f: 2 + 3 * f, n, seed, name)
    if name == "null_lin":
        return _lin_tv(lambda f: 3.0, n, seed, name)
    if name.startswith("alt_p"):                # alt_p2000 : delay alternates 2 / 5 with period 2000 samples
        P = int(name[5:])
        out = _lin_tv(lambda f, P=P, n=n: 2.0 if ((f * (n - 1)) % P) < P / 2 else 5.0, n, seed, name)
        out["meta"]["period"] = P
        return out
    if name.startswith("switch_f"):             # switch_f0.3 : delay 2 -> 5 at fraction 0.3
        frac = float(name.split("switch_f")[1])
        return _lin_tv(lambda f, fr=frac: 2.0 if f < fr else 5.0, n, seed, name)
    if name.startswith("switchsq_f"):           # mean-blind squared coupling with the switch at `frac`
        frac = float(name.split("switchsq_f")[1])
        return _sq_switch(n, seed, frac)
    # --- E1 stationary family
    if name.startswith("ar_by"):
        by = float(name[5:])
        return _stationary_var(n, seed, _lin_A(BX, by, {3: C}), [SD, SD], [1], label=name, by=by)
    joint = {"joint_2_5_eq": ({2: .5, 5: .5}, 0.0), "joint_2_5_uneq": ({2: .5, 5: .25}, 0.0),
             "joint_band_3to5": ({3: .3, 4: .3, 5: .3}, 0.0), "joint_2_5_ar": ({2: .5, 5: .5}, 0.6)}
    if name in joint:
        coup, by = joint[name]
        return _stationary_var(n, seed, _lin_A(BX, by, coup), [SD, SD], [1], label=name,
                               couplings={str(k_): v for k_, v in coup.items()}, by=by)
    if name == "two_sources":
        return _two_sources(n, seed, corr=False)
    if name == "corr_sources":
        return _two_sources(n, seed, corr=True)
    if name == "product_2_5":
        return _product(n, seed)
    if name == "lin_t3_m3":
        return _nongauss(n, seed, "t3")
    if name == "lin_mix_m3":
        return _nongauss(n, seed, "mix")
    if name.startswith("sparsepos_p"):          # positive-only sparse source (zeros off the fill value)
        return _sparse(n, seed, float(name.split("_p")[1]), signed=False)
    if name.startswith("sparse_p"):             # sparse_p0.5 : source exactly zero half the time, signed
        return _sparse(n, seed, float(name.split("_p")[1]), signed=True)
    raise ValueError(f"unknown system {name!r}")


def _sq_switch(n, seed, frac, c=0.80, by=0.5, sigma=0.3, burn=200):
    from atempo_datasets.meanblind import squared_coupling_ground_truth as sq_gt
    r = np.random.default_rng(seed)
    tot = n + burn
    x = r.normal(size=tot)
    eps = r.normal(0.0, sigma, tot)
    y = np.zeros(tot)
    cp = burn + int(frac * n)
    delay = np.where(np.arange(tot) < cp, 2.0, 5.0)
    for tt in range(1, tot):
        m = int(delay[tt])
        drive = c * (x[tt - m] ** 2 - 1.0) if tt - m >= 0 else 0.0
        y[tt] = by * y[tt - 1] + drive + eps[tt]
    params = inspect.signature(sq_gt).parameters
    kw = {k_: v for k_, v in dict(c=c, by=by, sigma=sigma).items() if k_ in params}
    gbd = {float(m): (lambda k, l, m=m: float(sq_gt(k, l, m=int(m), **kw))) for m in (2.0, 5.0)}
    return dict(src=x[burn:], tgt=y[burn:], delay=delay[burn:], gt_fn=None, gt_by_delay=gbd, extra_gt={},
                meta=dict(family="sq_switch", frac=frac, c=c, by=by, sigma=sigma))


E1_SYSTEMS = ["ar_by0.0", "ar_by0.8", "ar_by0.95", "joint_2_5_eq", "joint_2_5_uneq", "joint_band_3to5",
              "joint_2_5_ar", "two_sources", "corr_sources", "product_2_5", "lin_t3_m3", "lin_mix_m3"]
PAPER_TV = ["switch", "switch_sq", "switch_sq_wk", "drift", "null"]
SPARSE_SYSTEMS = ["sparse_p0.0", "sparse_p0.5", "sparse_p0.8", "sparsepos_p0.5"]
REG_STATIONARY = ["flat_linear", "flat_joint", "lag_linear_m3_d4", "lag_nonlin_m3_d4", "lag_multisource",
                  "lag_sq_m20", "lag_vol_m20"]
