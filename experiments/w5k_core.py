"""Shared layer for every WEATHER-5K selection experiment.

One definition of each operation, because the duplicated copies are how the
lambda-selection bug survived: eleven scripts each carried their own six-line
ridge loop, ten of which minimised the pooled validation residual in RAW units.
With validation target variances spanning 9846.9 (wind direction) to 7.8 (wind
speed), that sum is ~99% a wind-direction criterion. WEATHER-5K standardises
targets and trains on the scaled values, so `choose_lambda` weights each
variable by its own variance. Nothing else may define it.

`score_many` is the other reason this module exists. Scoring one lag set at a
time rebuilds the 336-lag feature block for all 300 stations every time, then
uses 40-120 of its 1681 columns; with 200 lag sets that is 60,000 station
builds. Solving every W from the Gram matrices first and then making a single
pass over the stations makes it 300.
"""
from __future__ import annotations

import glob

import numpy as np

VARS = ["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP"]
NV, HORIZON = 5, 336
LAMBDAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5]

# Physical bands of the lag axis (hours), for reading a selected set.
BANDS = ["persistence", "sub-daily", "diurnal", "synoptic", "weekly", "boundary"]


def band_of(l, horizon=HORIZON):
    """persistence 1-3 h; diurnal = a multiple of 24 h within 1 h; sub-daily the
    rest below 24 h; weekly 168 h within 8 h; boundary the last 8 lags (329-336 h
    on the 336-h axis), where the amortised profile carries its ramp artefact;
    synoptic everything else."""
    if l <= 3:
        return "persistence"
    if l > horizon - 8:
        return "boundary"
    if l % 24 in (0, 1, 23):
        return "diurnal"
    if l < 24:
        return "sub-daily"
    if abs(l - 168) <= 8:
        return "weekly"
    return "synoptic"


# ------------------------------------------------------------------ profiles
def amortized_profile(te_dir, l_index=3, horizon=HORIZON):
    """Mean normalised dTE(k) over ordered pairs, on the full lag axis.

    Each pair is normalised by its own total before averaging so a single
    high-TE pair cannot dominate the ranking.
    """
    tot, n = np.zeros(horizon), 0
    for f in sorted(glob.glob(f"{te_dir}/te_*.npz")):
        z = np.load(f)
        g = np.clip(np.diff(z["global_kl"][:horizon, l_index], prepend=0.0), 0, None)
        if g.sum() <= 0:
            continue
        tot += g / g.sum(); n += 1
    return tot / max(n, 1), np.arange(1, horizon + 1), n


def matched_profile(mdir, prefix):
    """Mean normalised dTE for a per-cell estimator, on ITS OWN grid.

    The grid is read from each file rather than assumed: a designed-grid run
    has 67 entries and a full run 336, and scattering one onto the other's axis
    would place every score at the wrong lag.
    """
    acc, grid, n = None, None, 0
    for f in sorted(glob.glob(f"{mdir}/{prefix}_*.npz")):
        z = np.load(f)
        kg = np.asarray(z["k_grid"], int)
        v = np.nan_to_num(z["profile"], nan=0.0)
        if len(v) != len(kg):
            continue
        if grid is None:
            grid = kg
        elif len(kg) != len(grid) or (kg != grid).any():
            continue
        g = np.clip(np.diff(v, prepend=0.0), 0, None)
        if g.sum() <= 0:
            continue
        acc = g / g.sum() if acc is None else acc + g / g.sum()
        n += 1
    return (None, None, 0) if acc is None else (acc / n, grid, n)


def to_axis(vals, grid, horizon=HORIZON):
    """Scatter a profile defined on `grid` onto 1..horizon; lags with no score
    are -inf so they can never be selected."""
    out = np.full(horizon, -np.inf)
    out[grid - 1] = vals
    return out


# ------------------------------------------------------------------ rankings
def rolling_median(x, w=25):
    pad = np.pad(x, w // 2, mode="edge")
    return np.array([np.median(pad[i:i + w]) for i in range(len(x))])


def recover_period(vals, grid, lo=4, hi=60, drop_boundary=16):
    """Blind scan for the dominant period in a profile, on its own grid.

    Scores a candidate P by the ratio of mean profile value at multiples of P
    to the mean elsewhere. Run per estimator, so no estimator inherits a period
    recovered from another's profile.

    `drop_boundary` excludes the final lags, and IT CHANGES THE ANSWER, which
    the write-up must not gloss. k = max_k carries the amortization artefact and
    is itself a multiple of 48, so on the uncorrected profile that single
    inflated point promotes 48 h above 24 h (ratio 3.02 against 2.49). Excluding
    the artefact band puts 24 h first, but narrowly (1.98 against 1.85). The
    recovery of the diurnal period is therefore CONDITIONAL on already knowing
    about the artefact -- it is not an independent confirmation. Set
    drop_boundary=0 to reproduce the uncorrected scan.

    An elevation-over-immediate-neighbours statistic ranks 48 h first and 24 h
    third either way, so the result is metric-dependent as well; `scan_report`
    returns the alternatives rather than a single headline number.
    """
    keep = grid <= (grid.max() - drop_boundary) if drop_boundary else np.ones_like(grid, bool)
    v, g = vals[keep], grid[keep]
    out = []
    for P in range(lo, hi + 1):
        at = np.isin(g, np.arange(P, g.max() + 1, P))
        if at.sum() < 2 or (~at).sum() < 2:
            continue
        num, den = v[at].mean(), v[~at].mean()
        out.append((num / den if den > 0 else 0.0, P))
    out.sort(reverse=True)
    rank24 = next((i + 1 for i, (_, P) in enumerate(out) if P == 24), None)
    return out[0][1], rank24, out


def pick(score, n, anchor=0, min_phase_sep=0, period=24):
    """Top-n by score, optionally anchoring the leading lags and enforcing a
    minimum circular separation in phase (lag mod `period`).

    `period` is a parameter, not the constant 24, so an estimator can be given
    the period recovered from its own profile.
    """
    out = list(range(1, anchor + 1))[:n]
    order = [int(l) for l in (np.argsort(score)[::-1] + 1)
             if l not in out and np.isfinite(score[l - 1])]
    for l in order:
        if len(out) == n:
            break
        if min_phase_sep:
            ph = l % period
            if any(min(abs(ph - o % period), period - abs(ph - o % period))
                   < min_phase_sep for o in out):
                continue
        out.append(l)
    for l in order:                      # top up if the constraints bit too hard
        if len(out) == n:
            break
        if l not in out:
            out.append(l)
    return sorted(out[:n])


def phase_R(lags, period=24):
    """Circular concentration of the selected lags' phases (lag mod period).

    Counting DISTINCT phase values is the wrong statistic and gives the opposite
    answer: the raw top-8 has 7 distinct values yet R=0.77, because 22, 23, 0, 1,
    2 and 4 all cluster within a few hours of midnight on a 24-hour circle.
    """
    ph = np.asarray([l % period for l in lags])
    return float(abs(np.exp(2j * np.pi * ph / period).mean()))


def rank_variants(vals, grid, window=25, horizon=HORIZON):
    """The three corrections as independently switchable scores/flags.

    detrend  local excess over a rolling median, computed in GRID index space
             (the profile is only defined at the grid points)
    anchor   retain the leading lags, which the detrend removes along with the
             smooth early decay since persistence is not a LOCAL excess
    phase    forbid two lags in the same phase bin
    """
    return {"raw": to_axis(vals, grid, horizon),
            "detrend": to_axis(vals - rolling_median(vals, window), grid, horizon)}


# ------------------------------------------------------------------- fitting
def grams(X, idx, pred, stride, mu, sd):
    S = X.shape[0]
    t0 = idx[0] + np.arange(HORIZON, len(idx) - pred, stride)
    P = HORIZON * NV + 1
    XtX = np.zeros((P, P)); XtY = np.zeros((P, pred * NV))
    for s in range(S):
        F = np.concatenate([X[s][t0 - (l - 1)] for l in range(1, HORIZON + 1)], 1)
        F = np.concatenate([(F - mu) / sd,
                            np.ones((len(F), 1), np.float32)], 1).astype(np.float64)
        Y = X[s][t0[:, None] + np.arange(1, pred + 1)[None]].reshape(len(t0), -1)
        XtX += F.T @ F
        XtY += F.T @ Y.astype(np.float64)
    return XtX, XtY, len(t0) * S


def target_variance(X, idx, pred, stride):
    """Per-variable variance of the targets, for the standardised criterion."""
    t = idx[0] + np.arange(HORIZON, len(idx) - pred, stride)
    ysum = np.zeros(NV); ysq = np.zeros(NV); n = 0
    for s in range(X.shape[0]):
        Y = X[s][t[:, None] + np.arange(1, pred + 1)[None]].astype(np.float64)
        ysum += Y.sum((0, 1)); ysq += (Y ** 2).sum((0, 1)); n += Y.shape[0] * Y.shape[1]
    return ysq / n - (ysum / n) ** 2


def block(lags):
    return np.array([(l - 1) * NV + v for l in sorted(lags) for v in range(NV)]
                    + [HORIZON * NV], int)


def choose_lambda(A, B, V, Bv, ci, yvar, pred, lambdas=LAMBDAS, criterion="std"):
    """Ridge penalty chosen on validation error. Returns (lambda, W).

    criterion="std"    pooled validation MSE on STANDARDISED targets -- each
                       variable weighted by its own variance. This matches the
                       benchmark's training loss and is the default everywhere.
    criterion="raw"    pooled MSE in ORIGINAL units. Reported only to document
                       the bug it caused: with validation variances spanning
                       9846.9 (wind direction) to 7.8 (wind speed) this is ~99%
                       a wind-direction criterion, and the lambda it picks is
                       then applied to all five variables. Sea-level pressure
                       wants lambda=1 at every budget and is given 1000.
    criterion="pervar" one lambda per output variable (a separate model each);
                       an upper bound, and it agrees with "std" to ~0.001.

    Ridge is equivariant to output scaling, so no individual fit is distorted by
    raw targets -- the entire effect is in which lambda gets selected.
    """
    ycols = [np.array([t * NV + v for t in range(pred)], int) for v in range(NV)]
    res = np.empty((len(lambdas), NV))
    Ws = []
    for i, lam in enumerate(lambdas):
        W = np.linalg.solve(A[np.ix_(ci, ci)] + lam * np.eye(len(ci)), B[ci])
        Ws.append(W)
        for v in range(NV):
            Wv = W[:, ycols[v]]
            res[i, v] = (float(((V[np.ix_(ci, ci)] @ Wv) * Wv).sum())
                         - 2 * float((Wv * Bv[np.ix_(ci, ycols[v])]).sum()))
    if criterion == "std":
        i = int(np.argmin((res / yvar).sum(1)))
        return lambdas[i], Ws[i]
    if criterion == "raw":
        i = int(np.argmin(res.sum(1)))
        return lambdas[i], Ws[i]
    if criterion == "pervar":
        # stitch each variable's own best solution into one weight matrix
        W = np.empty_like(Ws[0])
        lams = []
        for v in range(NV):
            iv = int(np.argmin(res[:, v]))
            W[:, ycols[v]] = Ws[iv][:, ycols[v]]
            lams.append(lambdas[iv])
        return lams, W
    raise ValueError(criterion)


def score_many(X, mu, sd, A, B, V, Bv, yvar, rows, pred, lag_sets, verbose=True,
               criterion="std"):
    """Test MAE per variable for MANY lag sets, in ONE pass over the stations.

    `lag_sets` maps a name to a list of lags. Every W is solved from the Gram
    matrices first (no station data needed), then each station's feature block
    is built once and reused for every lag set.
    """
    fits = {}
    for name, lags in lag_sets.items():
        ci = block(lags)
        lam, W = choose_lambda(A, B, V, Bv, ci, yvar, pred, criterion=criterion)
        fits[name] = (ci, W, lam)
    if verbose:
        print(f"  solved {len(fits)} lag sets; one station pass", flush=True)

    ae = {name: np.zeros(NV) for name in fits}
    n = 0
    for s in range(X.shape[0]):
        F = np.concatenate([X[s][rows - (l - 1)] for l in range(1, HORIZON + 1)], 1)
        F = np.concatenate([(F - mu) / sd, np.ones((len(F), 1), np.float32)], 1)
        T = X[s][rows[:, None] + np.arange(1, pred + 1)[None]]
        for name, (ci, W, _) in fits.items():
            P = (F[:, ci] @ W).reshape(-1, pred, NV)
            ae[name] += np.abs(P - T).sum((0, 1))
        n += len(rows) * pred
    return ({k: v / n for k, v in ae.items()},
            {k: f[2] for k, f in fits.items()})


def load_split(npz_path, pred, stride_train=12, stride_eval=6, verbose=True):
    """Everything downstream needs: data, normalisation, Grams, variances."""
    import time
    z = np.load(npz_path)
    X, TIM = z["data"], z["time"]
    yr = TIM[:, 0]
    seg = {"train": np.where(yr <= 2021)[0], "val": np.where(yr == 2022)[0],
           "test": np.where(yr == 2023)[0]}
    S = X.shape[0]
    tt = seg["train"][0] + np.arange(HORIZON, len(seg["train"]) - pred, 24 * 30)
    samp = np.concatenate([np.concatenate([X[s][tt - (l - 1)]
                                           for l in range(1, HORIZON + 1)], 1)
                           for s in np.linspace(0, S - 1, 40).astype(int)])
    mu, sd = samp.mean(0), samp.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    del samp
    t0 = time.time()
    A, B, _ = grams(X, seg["train"], pred, stride_train, mu, sd)
    V, Bv, _ = grams(X, seg["val"], pred, stride_eval, mu, sd)
    yvar = target_variance(X, seg["val"], pred, stride_eval)
    rows = seg["test"][0] + np.arange(HORIZON, len(seg["test"]) - pred, stride_eval)
    if verbose:
        print(f"Grams built ({time.time()-t0:.0f}s); target variances "
              + "  ".join(f"{v}={yvar[i]:.1f}" for i, v in enumerate(VARS)),
              flush=True)
    return dict(X=X, mu=mu, sd=sd, A=A, B=B, V=V, Bv=Bv, yvar=yvar, rows=rows,
                pred=pred, seg=seg)
