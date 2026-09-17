"""Characterizations of a TE(k, l) matrix, used as evaluation metrics.

Any estimator can produce the matrix M[k-1, l-1] = TE(k, l) (ours in one fit,
baselines cell by cell), so these apply to every method equally and let the
comparison be about the *structure recovered*, not just a single number.

Groups:
  lag structure     marginal_gains, detect_lags, lag_spectrum
  self-consistency  diagnostics — properties the TRUE matrix must satisfy, so
                    violations bound estimation error WITHOUT ground truth
  direction         directional_asymmetry
  accuracy          accuracy (vs an analytic ground-truth matrix), both
                    whole-matrix and at the true-delay cell
"""

from __future__ import annotations

import numpy as np


def marginal_gains(M: np.ndarray) -> np.ndarray:
    """dTE(k, l) = TE(k, l) - TE(k-1, l), with TE(0, l) = 0.
    Information added by source lag k given the shallower lags."""
    return np.diff(M, axis=0, prepend=0.0)


def detect_lags(M: np.ndarray, tau: float = 0.25, floor: float = 0.01) -> list[int]:
    """Lags whose marginal gain (pooled over l) clears both a relative and an
    absolute threshold. Empty list = no lag detected, the correct answer when
    the true delay lies outside the trained range.

    `floor` is in NATS, so it only means something for an estimator of TE in
    nats. Applied to a quantity on another scale it silently turns "found the
    lag, small magnitude" into "found nothing": the Liang flows are nats per
    unit TIME and run ~10x smaller, and on 4 systems they put the peak on the
    right lag yet fell under 0.01 and scored zero. Callers must pass
    `floor=0.0` for anything in
    `tempo.baselines.RELATIVE_DETECTION_ONLY`, which
    `experiments/analyze.py` does. The cost of floor=0.0 is that the relative
    rule alone decides, so "no lag" becomes unreachable for those methods --
    read their false-positive behaviour off the NULL direction instead.
    """
    dte = marginal_gains(M).mean(axis=1)
    if dte.size == 0 or dte.max() <= 0:
        return []
    return [k + 1 for k, v in enumerate(dte) if v > max(tau * dte.max(), floor)]


def lag_spectrum(M: np.ndarray) -> dict:
    """Treat the (clipped) marginal gains pooled over l as a distribution over
    source lags and summarize it.

    centroid       mean causal delay (continuous, not an integer argmax)
    spread         std of the delay distribution
    participation  effective number of contributing lags:
                   (sum p)^2 / sum p^2 -> 1 for a single clean delay
    total          total transfer entropy at the deepest lag
    """
    dte = np.clip(marginal_gains(M).mean(axis=1), 0.0, None)
    ks = np.arange(1, len(dte) + 1)
    total = float(dte.sum())
    if total <= 0:
        return dict(centroid=float("nan"), spread=float("nan"),
                    participation=float("nan"), total=0.0)
    p = dte / total
    centroid = float((p * ks).sum())
    spread = float(np.sqrt((p * (ks - centroid) ** 2).sum()))
    participation = float(1.0 / np.square(p).sum())
    return dict(centroid=centroid, spread=spread,
                participation=participation, total=total)


def diagnostics(M: np.ndarray) -> dict:
    """Ground-truth-free self-consistency checks.

    The true TE surface is non-negative, non-decreasing in k, and (for the
    single-delay systems studied here) essentially rank 1. Violations are
    therefore attributable to estimation error and can be reported on real
    data where no ground truth exists.
    """
    M = np.asarray(M, dtype=float)
    # An estimator that fails outright returns a matrix of NaN (agm does this on
    # every K=30 long-delay system). That is a result worth recording, but SVD
    # raises LinAlgError on it, which would take the whole analysis pass down --
    # so report the diagnostics as NaN and let the caller drop them.
    if not np.isfinite(M).all():
        return dict(monotonicity_violation=float("nan"), n_violations=-1,
                    negativity=float("nan"), rank1_energy=float("nan"),
                    sigma2_over_sigma1=float("nan"))
    dk = np.diff(M, axis=0)
    s = np.linalg.svd(M, compute_uv=False) if min(M.shape) > 1 else np.array([np.abs(M).max()])
    energy = float(np.square(s).sum())
    return dict(
        monotonicity_violation=float(min(dk.min(), 0.0) if dk.size else 0.0),
        n_violations=int((dk < 0).sum()),
        negativity=float(min(M.min(), 0.0)),
        rank1_energy=float(s[0] ** 2 / energy) if energy > 0 else float("nan"),
        sigma2_over_sigma1=float(s[1] / s[0]) if len(s) > 1 and s[0] > 0 else 0.0,
    )


def conditioning_sensitivity(M: np.ndarray) -> dict:
    """How much apparent transfer is explained away by deeper target history.

    dTE/dl along the conditioning axis. Genuine transfer is largely
    insensitive to l once the target's relevant past is included, so a steep
    decline is evidence that the apparent "causality" is mostly the target's
    own autocorrelation being credited to the source.

    mean_dl, min_dl   average / worst per-step change along l
    relative_decline  (TE at l=1 - TE at l=L) / TE at l=1, at the deepest k;
                      ~0 = robust to conditioning depth, large = suspect
    """
    if M.shape[1] < 2:
        return dict(mean_dl=float("nan"), min_dl=float("nan"),
                    relative_decline=float("nan"))
    dl = np.diff(M, axis=1)
    first, last = M[-1, 0], M[-1, -1]
    rel = float((first - last) / first) if abs(first) > 1e-12 else float("nan")
    return dict(mean_dl=float(dl.mean()), min_dl=float(dl.min()),
                relative_decline=rel)


def classify_mechanism(M: np.ndarray, participation_thresh: float = 1.6,
                       spread_thresh: float = 0.25,
                       total_floor: float = 0.01) -> dict:
    """Label the coupling mechanism from the shape of the lag profile.

    The lag spectrum separates three regimes that differ in mechanism, not
    just in delay:

      single_sharp     one delay, memoryless driver — a step profile
                       (participation ~ 1, spread ~ 0)
      single_smeared   one delay, autocorrelated driver — information leaks
                       into earlier lags, so the profile rises gradually
                       (participation ~ 1, spread > 0)
      multiple         several distinct delays (participation > threshold)
      none             no transfer above the noise floor

    Returns the label with the features it was derived from.
    """
    spec = lag_spectrum(M)
    if not np.isfinite(spec["total"]) or spec["total"] < total_floor:
        label = "none"
    elif spec["participation"] > participation_thresh:
        label = "multiple"
    elif spec["spread"] > spread_thresh:
        label = "single_smeared"
    else:
        label = "single_sharp"
    return dict(mechanism=label, mech_participation=spec["participation"],
                mech_spread=spec["spread"], mech_total=spec["total"])


def surrogate_pvalues(M: np.ndarray, M_surrogates: list[np.ndarray]) -> dict:
    """Per-cell permutation p-values against surrogate matrices.

    M_surrogates are matrices estimated on data where the source was
    circularly shifted (coupling destroyed, marginals and autocorrelation
    preserved), so they give the estimator's own null AT THIS sample size and
    dimensionality — including any bias it manufactures.

    p[k, l] = (1 + #{surrogate >= observed}) / (1 + n_surrogates)
    """
    S = np.stack(M_surrogates)  # (n, K, L)
    n = len(M_surrogates)
    p = (1.0 + (S >= M[None]).sum(axis=0)) / (1.0 + n)
    return dict(pvalues=p, significant=p <= 0.05,
                null_mean=S.mean(axis=0), null_max=S.max(axis=0),
                n_significant=int((p <= 0.05).sum()), n_cells=int(p.size),
                min_pvalue=float(p.min()), n_surrogates=n)


def local_surface_metrics(L: np.ndarray, delay: np.ndarray | None = None,
                          n_blocks: int = 4) -> dict:
    """Characterize a (window x lag) local-TE surface.

    L[i, k-1] is the local TE of window i when k source lags are used, so
    marginal gains along k localize *which lag* carried information at
    *which moment*. Splitting time into blocks and tracking the ridge gives a
    nonstationarity read-out: a constant ridge means a fixed delay, a moving
    one means the delay drifted.

    temporal_concentration  fraction of total local TE in the top 5% of
                            windows (1.0 = perfectly event-like, 0.05 = flat)
    block_ridges            argmax lag per time block
    ridge_drift             last block's ridge minus the first block's
    ridge_accuracy          fraction of blocks whose ridge matches the true
                            active delay (when `delay` is supplied)
    """
    gains = np.diff(L, axis=1, prepend=0.0)
    total_per_window = L[:, -1]
    order = np.argsort(total_per_window)[::-1]
    top = max(1, int(0.05 * len(order)))
    tot = float(np.clip(total_per_window, 0, None).sum())
    concentration = float(np.clip(total_per_window[order[:top]], 0, None).sum() / tot) \
        if tot > 0 else float("nan")

    blocks = np.array_split(np.arange(len(L)), n_blocks)
    ridges = [int(np.argmax(np.clip(gains[b], 0, None).mean(axis=0))) + 1 for b in blocks]
    out = dict(temporal_concentration=concentration, block_ridges=ridges,
               ridge_drift=int(ridges[-1] - ridges[0]))
    if delay is not None:
        truth = [int(np.round(np.median(delay[b]))) for b in blocks]
        out["block_true_delays"] = truth
        out["ridge_accuracy"] = float(np.mean([r == t for r, t in zip(ridges, truth)]))
    return out


def directional_asymmetry(M_xy: np.ndarray, M_yx: np.ndarray) -> dict:
    """D = TE_{X->Y}(k, l) - TE_{Y->X}(k, l), element-wise.

    Note the two matrices condition on different sets: in M_yx, k indexes
    lags of Y (as source) and l lags of X (as conditioning). D is therefore a
    comparison at matched (k, l) indices, not of the same conditional.

    dominant_lag   source lag with the largest |net| flow
    net_total      net flow at the deepest (k, l)
    consistency    fraction of cells agreeing with the overall sign — 1.0
                   means the direction of flow is unambiguous across lags
    """
    D = M_xy - M_yx
    # D inherits the cumulative TE profile, which is non-decreasing in k, so
    # argmax|D| always drifts toward large k. Localize on the MARGINAL gain
    # of D instead — the lag at which net flow actually appears — pooled over
    # l and taken in absolute value so it works whichever direction dominates.
    dD = marginal_gains(D).mean(axis=1)
    sign = np.sign(D[-1, -1]) if D[-1, -1] != 0 else 1.0
    nonzero = D[np.abs(D) > 1e-12]
    return dict(
        dominant_lag=int(np.argmax(np.abs(dD))) + 1,
        dominant_gain=float(dD[int(np.argmax(np.abs(dD)))]),
        net_total=float(D[-1, -1]),
        max_abs=float(np.abs(D).max()),
        consistency=float((np.sign(nonzero) == sign).mean()) if nonzero.size else float("nan"),
    )


def accuracy(M: np.ndarray, M_gt: np.ndarray,
             true_lags: list[int] | None = None) -> dict:
    """Matrix accuracy against an analytic ground-truth matrix.

    `rmse`, `max_abs_error` and `mean_bias` are ABSOLUTE, in nats. That makes
    them fine per system and misleading the moment they are averaged ACROSS
    systems: true TE at the planted delay ranges from 0.11 (`lag_linear_m20`)
    to 0.99 (`lag_sq_m20`) in this registry, a 9x spread, so a mean of RMSEs
    is dominated by the high-TE systems no matter how the systems are
    weighted. (RMSE is not, as an earlier version of this docstring claimed,
    dominated by the near-zero k < k* rows -- it squares errors, so a miss at
    the delay dominates the many small errors below it. `var` on `lag_sq_m20`
    is exact on all 57 sub-delay cells and still scores RMSE 0.60.)

    `relerr_true_lag` is the same error made scale-free, at the cell that
    carries the signal: TE(k*, l=1) where k* is the DEEPEST planted delay, so
    the whole planted structure is inside the source window and the ground
    truth is the total transfer. For the single-delay systems (most of the
    registry) k* is just the planted lag; for `lag_linear_two` and
    `lag_linear_spread` it is the last of them. Being a ratio, it lets every
    system carry equal weight in a pooled mean -- which is the only pooling
    this project reports. NaN where the delay lies off the end of the grid.
    """
    err = M - M_gt
    out = dict(
        rmse=float(np.sqrt(np.square(err).mean())),
        max_abs_error=float(np.abs(err).max()),
        mean_bias=float(err.mean()),
    )
    if true_lags:
        k = max(true_lags)
        if k <= M.shape[0]:
            est, truth = float(M[k - 1, 0]), float(M_gt[k - 1, 0])
            out["te_at_true_lag"] = est
            out["gt_at_true_lag"] = truth
            out["relerr_true_lag"] = (100.0 * abs(est - truth) / abs(truth)
                                      if abs(truth) > 1e-9 else float("nan"))
    return out


def characterize(M_xy: np.ndarray, M_yx: np.ndarray | None = None,
                 M_gt: np.ndarray | None = None, true_lags: list[int] | None = None,
                 tau: float = 0.25, floor: float = 0.01) -> dict:
    """All characterizations of one estimated matrix (plus its reverse
    direction and ground truth when available), flattened into one dict."""
    out = {}
    detected = detect_lags(M_xy, tau, floor)
    out["detected_lags"] = detected
    if true_lags is not None:
        out["lag_exact_match"] = bool(detected == sorted(true_lags))
        # Top-1: is the STRONGEST detected lag a planted one? Membership, not
        # equality with the first planted delay -- a per-lag method peaks at
        # the STRONGEST delay while cumulative TE's marginal gain peaks at the
        # FIRST, so scoring against `sorted(true_lags)[0]` marked a correct
        # answer wrong on every multi-delay system. On `lag_linear_two`
        # (delays 2 and 4) both `pcmi` and `liang` peak at 4 -- genuinely
        # planted -- and used to score 0; `mine` and `ccmi` were hit too.
        # Single-delay systems (most of the registry) are unaffected, and so
        # is TEMPO, which resolves one clean lag either way.
        gains = marginal_gains(M_xy).mean(axis=1)
        peak = (detected[int(np.argmax([gains[k - 1] for k in detected]))]
                if detected else None)
        out["lag_peak"] = peak
        out["lag_top1_correct"] = bool(peak is not None and peak in set(true_lags))
    out.update({f"spectrum_{k}": v for k, v in lag_spectrum(M_xy).items()})
    out.update({f"diag_{k}": v for k, v in diagnostics(M_xy).items()})
    out.update({f"cond_{k}": v for k, v in conditioning_sensitivity(M_xy).items()})
    out.update(classify_mechanism(M_xy))
    if M_yx is not None:
        out.update({f"asym_{k}": v for k, v in directional_asymmetry(M_xy, M_yx).items()})
    if M_gt is not None:
        out.update({f"acc_{k}": v
                    for k, v in accuracy(M_xy, M_gt, true_lags).items()})
    return out


def shift_equivariance(shifts, detected_lags) -> dict:
    """How does a direction's detected lag respond to a CONTROLLED shift?

    A stronger direction test than comparing TE magnitudes across directions.
    Apply a known shift s to one of the two series, re-detect the lag in a
    given direction, and regress the detected lag on s. The SLOPE identifies
    what kind of relation that direction holds:

        slope ~ +1   a genuine lagged relation that the shift moves forward:
                     the shift acts ON this direction's source
        slope ~ -1   a genuine lagged relation in the opposite sense -- the
                     same shift moves it the other way. This is what a real
                     feedback direction looks like, NOT a null
        slope ~  0   no positive-lag structure for the shift to move. Either
                     the direction is spurious (shared autocorrelation, or the
                     in-sample floor of the estimator), or the relation is
                     contemporaneous/anticipatory and therefore outside what
                     TE can represent, since TE only sees the source's past

    Why this beats directional asymmetry (`directional_asymmetry`): that
    statistic compares TE(X->Y) against TE(Y->X), so it is confounded whenever
    the two series have different marginals or self-predictability -- the two
    directions then sit on different in-sample floors and the comparison
    measures the floors, not the coupling. This compares each direction
    against ITSELF across a manipulation, so the floor is held fixed and
    cancels. It also needs no analytic ground truth in either direction.

    It is estimator-agnostic: it consumes detected lags, so it works for any
    method that returns one.

    Verified analytically on the bidirectional linear-Gaussian systems (x->y
    at lag 2, y->x at lag 4): shifting x by s moves the forward peak to 2+s
    and the reverse peak to 4-s, giving slopes +1 and -1 exactly.

    shifts, detected_lags: matched sequences, one entry per shift applied.
    Returns slope, intercept, Pearson r, and a categorical reading.
    """
    s = np.asarray(shifts, dtype=float)
    k = np.asarray(detected_lags, dtype=float)
    if len(s) != len(k) or len(s) < 2:
        raise ValueError("need matched shifts and detected lags, at least 2")
    if s.std() == 0:
        raise ValueError("shifts must vary")
    slope, intercept = np.polyfit(s, k, 1)
    r = float(np.corrcoef(s, k)[0, 1]) if k.std() > 0 else 0.0
    if abs(slope) < 0.3 or abs(r) < 0.5:
        reading = "no representable lagged relation (spurious, or lag <= 0)"
    elif slope > 0:
        reading = "genuine lagged relation; the shift acts on this source"
    else:
        reading = "genuine lagged relation in the opposite sense (feedback)"
    return dict(slope=float(slope), intercept=float(intercept), r=r,
                reading=reading)
