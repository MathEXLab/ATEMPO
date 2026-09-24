"""Lag profiles on WEATHER-5K for every classical / neural TE baseline.

Output schema matches results/weather5k/matched/ exactly (profile, k_grid, source,
target, method, cond_l, ramp, seconds), so w5k_core.matched_profile reads these
with no special casing and they drop straight into the estimator comparison.

HOW EACH IS CALLED, and why they differ:
  VAR, NPEET, CCMI, NJEE  are WINDOW estimators of I(Y; X_1:k | Z). They get the
      SAME pooled windows as the ATEMPO fit (w5k_te.pooled_windows), sliced to
      Xp[:, :k], so the comparison is like-for-like.
  Liang-Kleeman  is a RATE measure on a series with a timestep, not a window
      statistic. It is evaluated per station and averaged. Its own docstring
      warns that probing delay k shifts by k-1, not k -- verified in
      tests_liang_offset.py before this sweep was trusted.
  PCMI  is SYMBOLIC and PER-LAG, not cumulative in k. pcmi_profile returns the
      whole profile in one call and is read directly; passing it through
      pcmi_estimate would impose a monotone form it does not have.
  CCMI, NJEE  reach the pooled windows through `ccmi_from_windows` /
      `njee_from_windows`. Their series entry points cut their own windows via
      _flat_windows, which cannot express rows pooled over 300 stations; the
      window functions are the same arithmetic with the windowing lifted out,
      verified bit-identical against the series path.

NPEET is run on the 67-point grid rather than all 336: it is a kNN CMI, so at
k=336 the conditioning block is 360-dimensional and nearest neighbours cease to
mean anything. It is reported with that caveat rather than silently trusted.

CCMI and NJEE share that grid for a DIFFERENT reason -- cost, not breakdown.
Both are neural, so neither has NPEET's kNN failure: CCMI's only kNN step fits
on Z alone (24-dim, independent of k) and NJEE uses none. They could run all
336 lags, at ~8x the compute for lag resolution the dense part of the grid
already provides -- GRID67 is consecutive 1..24, so the diurnal peak is fully
resolved. Note that on the sparse tail the differencing in
w5k_core.matched_profile yields per-INTERVAL gains, not per-lag.

    python experiments/w5k_baselines_sweep.py --methods liang pcmi dtw
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

VARS = ["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP"]
GRID67 = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,26,30,
          34,38,42,46,48,50,54,58,62,66,70,72,80,88,96,104,112,120,128,136,144,
          152,160,168,184,192,200,216,232,240,248,264,280,288,296,312,320,328,
          330,333,336]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("results/weather5k/stations_300.npz"))
    p.add_argument("--methods", nargs="+",
                   default=["liang", "pcmi", "dtw"],
                   choices=["liang", "pcmi", "npeet", "dtw",
                            "ccmi", "njee"])
    p.add_argument("--max-k", type=int, default=336)
    p.add_argument("--cond-l", type=int, default=24)
    p.add_argument("--n-samples", type=int, default=16000)
    p.add_argument("--n-stations-series", type=int, default=40,
                   help="stations averaged for the series-based methods")
    p.add_argument("--npeet-cap", type=int, default=2000)
    p.add_argument("--dtw-band", type=int, default=400,
                   help="Sakoe-Chiba half-width; must exceed --max-k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/weather5k/baselines"))
    p.add_argument("--full-grid", action="store_true",
                   help="run npeet/ccmi/njee on all 1..max_k lags instead of GRID67 "
                        "(~5x the cost; NPEET is degenerate at large k, see above)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import sys
    sys.path.insert(0, "experiments")
    from w5k_te import pooled_windows
    from atempo import baselines as B

    z = np.load(a.npz)
    X, TIM = z["data"], z["time"]
    rows = np.where(TIM[:, 0] <= 2021)[0]                 # TRAIN ONLY
    doy = (TIM[rows, 1].astype(np.float64) - 1) / 365.0
    print(f"{X.shape[0]} stations, {len(rows)} train hours\n", flush=True)

    def zsc(v):
        v = v.astype(np.float64)
        return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)

    for method in a.methods:
        grid = (GRID67 if (method in ("npeet", "ccmi", "njee") and not a.full_grid)
                else list(range(1, a.max_k + 1)))
        print(f"=== {method}  ({len(grid)} lags x 25 pairs)", flush=True)
        for i, src in enumerate(VARS):
            for j, tgt in enumerate(VARS):
                out = a.out / f"{method}_{src}_to_{tgt}.npz"
                if out.exists():
                    continue
                t0 = time.time()
                prof = np.full(len(grid), np.nan)
                try:
                    if method in ("npeet", "ccmi", "njee"):
                        rng = np.random.default_rng(a.seed)
                        Y, Xp, Zp, _ = pooled_windows(X, rows, doy, i, j,
                                                      a.max_k, a.cond_l,
                                                      a.n_samples, rng)
                        y = Y[:, 0]
                        for n_, k in enumerate(grid):
                            if method == "npeet":
                                from npeet import entropy_estimators as ee
                                m = min(len(Y), a.npeet_cap)
                                prof[n_] = float(ee.cmi(Y[:m].tolist(), Xp[:m, :k].tolist(),
                                                        Zp[:m].tolist(), k=3)) * np.log(2)
                            elif method == "ccmi":
                                prof[n_] = B.ccmi_from_windows(
                                    Y, Xp[:, :k], Zp, seed=a.seed)
                            elif method == "njee":
                                prof[n_] = B.njee_from_windows(
                                    Y, Xp[:, :k], Zp, seed=a.seed)
                    else:
                        # series-based: per station, then averaged
                        acc, n_ok = np.zeros(len(grid)), 0
                        sel = np.linspace(0, X.shape[0] - 1, a.n_stations_series).astype(int)
                        for s_ in sel:
                            ss, tt = zsc(X[s_, rows, i]), zsc(X[s_, rows, j])
                            ok = np.isfinite(ss) & np.isfinite(tt)
                            ss, tt = ss[ok], tt[ok]
                            if len(ss) < a.max_k + 100:
                                continue
                            if method == "dtw":
                                # band is the Sakoe-Chiba half-width and MUST
                                # exceed the largest delay probed, or the path
                                # cannot physically reach that offset and the
                                # profile reads 0 there (see dtw_profile's
                                # docstring). 336 lags therefore needs >336.
                                v = B.dtw_profile(ss, tt, max_k=a.max_k,
                                                  band=a.dtw_band)
                            elif method == "liang":
                                # No k+1 here any more. That compensated an
                                # off-by-one INSIDE liang_at_lag (a wrong
                                # shift=k-1), which has been fixed at source --
                                # shift=k now recovers a pure planted lag
                                # exactly. Keeping the +1 would double-correct
                                # and put the diurnal peak at 23.
                                # |T| because the flow is signed and the papers
                                # report magnitude; clipping it dropped the
                                # negative branch on 17 of 25 pairs.
                                v = np.abs([B.liang_at_lag(ss, tt, k=k)
                                            for k in grid])
                            else:
                                v = B.pcmi_profile(ss, tt, max_k=a.max_k, l=1)
                            if np.isfinite(v).all():
                                acc += v; n_ok += 1
                        prof = acc / max(n_ok, 1)
                        # SCHEMA: `profile` is CUMULATIVE in k for every method,
                        # because w5k_core.matched_profile differences it. PCMI,
                        # Liang and DTW are PER-LAG, so they are accumulated
                        # here. Storing them raw double-differences them: it
                        # moved Liang's top-8 from [8,9,10,20,21,22,23,46] to
                        # [1,2,3,4,5,6,7,20] and its phase concentration from
                        # 0.25 to 0.71, i.e. a different selector entirely.
                        prof = np.cumsum(np.clip(prof, 0, None))
                except Exception as e:
                    print(f"  !! {src}->{tgt}: {type(e).__name__}: {str(e)[:70]}", flush=True)
                g = np.diff(np.nan_to_num(prof), prepend=0.0)
                mid = [n_ for n_, k in enumerate(grid) if 150 <= k <= 300]
                ramp = (np.mean(g[-4:]) / (np.mean(np.abs(g[mid])) + 1e-12)) if mid else np.nan
                np.savez_compressed(out, profile=prof, k_grid=np.array(grid),
                                    source=src, target=tgt, method=method,
                                    cond_l=a.cond_l, ramp=ramp,
                                    seconds=time.time() - t0)
                print(f"  {src:9s} -> {tgt:9s}  last={prof[-1]:+.4f}  "
                      f"ramp={ramp:7.2f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(dict(method=method, n_lags=len(grid), cond_l=a.cond_l,
                       n_samples=a.n_samples, seed=a.seed),
                  open(a.out / f"config_{method}.json", "w"), indent=1)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
