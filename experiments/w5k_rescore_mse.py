"""Re-score the WEATHER-5K ridge lag sets in MSE as well as MAE.

results/weather5k/ridge/*.csv hold test MAE only. The paper's Table 1 reports the
benchmark's normalised MSE, so the ridge budget-sweep panel needs the same
metric. This re-solves exactly the lag sets used by that panel (reference,
random draws, geometric grids and the raw estimator rankings from
final/all_lagsets.csv, both candidate pools: the full 336-lag pool and the
designed 67-lag grid used by the estimators that were intractable on the full
pool) with the same ridge, the same lambda
criterion and the same test rows as experiments/w5k_final.py, and writes per
variable MAE and MSE plus the benchmark-normalised MSE
(mean over variables of MSE_v / sigma_v^2 with the loader's fixed sigma).

    python experiments/w5k_rescore_mse.py            # -> results/weather5k/ridge/panel_c_scores.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w5k_core import (HORIZON, NV, VARS, block, choose_lambda, load_split,  # noqa: E402
                      matched_profile, amortized_profile, pick, to_axis)
BUDGETS = [8, 12, 16, 24]
EXTRA_BUDGETS = [48]          # extends the ridge sweep to the benchmark's full 240-feature input size




# fixed global scaler of WEATHER-5K/data_provider/station_dataset.py
SIGMA = np.array([13.08167293, 12.13875438, 99.67403125, 2.65729403, 9.17480999])


_G = {}


def _station_chunk(idx):
    X, mu, sd, rows, pred, fits = (_G[k] for k in ("X", "mu", "sd", "rows", "pred", "fits"))
    ae = {k: np.zeros(NV) for k in fits}
    se = {k: np.zeros(NV) for k in fits}
    for s in idx:
        F = np.concatenate([X[s][rows - (l - 1)] for l in range(1, HORIZON + 1)], 1)
        F = np.concatenate([(F - mu) / sd, np.ones((len(F), 1), np.float32)], 1)
        T = X[s][rows[:, None] + np.arange(1, pred + 1)[None]].astype(np.float64)
        for name, (ci, W, _) in fits.items():
            D = (F[:, ci] @ W).reshape(-1, pred, NV) - T
            ae[name] += np.abs(D).sum((0, 1))
            se[name] += (D ** 2).sum((0, 1))
    return ae, se


def score_many_mse(X, mu, sd, A, B, V, Bv, yvar, rows, pred, lag_sets, workers=24):
    fits = {}
    for name, lags in lag_sets.items():
        ci = block(lags)
        lam, W = choose_lambda(A, B, V, Bv, ci, yvar, pred)
        fits[name] = (ci, W, lam)
    print(f"  solved {len(fits)} lag sets; station pass on {workers} workers", flush=True)
    _G.update(X=X, mu=mu, sd=sd, rows=rows, pred=pred, fits=fits)
    chunks = np.array_split(np.arange(X.shape[0]), workers)
    t0 = time.time()
    with Pool(workers) as pool:                      # fork: the arrays above are shared copy-on-write
        parts = pool.map(_station_chunk, chunks)
    ae = {k: sum(p_[0][k] for p_ in parts) for k in fits}
    se = {k: sum(p_[1][k] for p_ in parts) for k in fits}
    n = X.shape[0] * len(rows) * pred
    print(f"  station pass done in {time.time()-t0:.0f}s", flush=True)
    return ({k: v / n for k, v in ae.items()}, {k: v / n for k, v in se.items()},
            {k: f[2] for k, f in fits.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=Path("results/weather5k/stations_300.npz"))
    p.add_argument("--lagsets", type=Path, default=Path("results/weather5k/ridge/all_lagsets.csv"))
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", type=Path, default=Path("results/weather5k/ridge/panel_c_scores.csv"))
    p.add_argument("--pred_len", type=int, default=168)
    p.add_argument("--extra-profiles", type=Path, default=Path("results/weather5k/baselines_full"),
                   help="dir of full-grid npz profiles (npeet/ccmi/njee); their raw top-n lag sets "
                        "are added on the full pool, keyed raw|<n>|<NAME> like the driver's")
    a = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    L = pd.read_csv(a.lagsets)
    L = L[L.family.isin(["reference", "random", "geometric", "estimator"])]
    L = L[~L.selector.isin(["uniform", "logspace", "VAR (raw)"])]                  # not part of the paper
    sets = {r.key: [int(x) for x in str(r.lags).split()] for r in L.itertuples()}
    extra = []
    if a.extra_profiles.exists():
        for prefix, name in (("npeet", "NPEET"), ("ccmi", "CCMI"), ("njee", "NJEE")):
            v, g, n = matched_profile(a.extra_profiles, prefix)
            if v is None or len(g) != HORIZON or n < 25:
                print(f"  extra {name}: {n} pairs on a {0 if g is None else len(g)}-point grid -- skipped", flush=True)
                continue
            for nb in BUDGETS:
                lags = pick(to_axis(v, g), nb)
                key = f"raw|{nb}|{name}"
                sets[key] = lags
                extra.append(dict(key=key, family="estimator", selector=f"{name} (raw)", pool="full (336)",
                                  budget=nb, n_lags=nb, lags=" ".join(map(str, lags))))
            print(f"  extra {name}: full-grid profile over {n} pairs -> raw top-n sets added", flush=True)
    # ---- 48-lag (240-feature) sets for every full-pool selector, random null and grids ----
    profiles = {"ATEMPO": amortized_profile("results/weather5k/te_h256")[:2]}
    for prefix, d_, name in (("mine_full", "results/weather5k/matched", "MINE"), ("pcmi", "results/weather5k/baselines", "PCMI"),
                             ("liang", "results/weather5k/baselines", "Liang"), ("dtw", "results/weather5k/baselines", "DTW"),
                             ("npeet", a.extra_profiles, "NPEET"), ("ccmi", a.extra_profiles, "CCMI"), ("njee", a.extra_profiles, "NJEE")):
        v, g, n = matched_profile(str(d_), prefix)
        if v is not None and len(g) == HORIZON:
            profiles[name] = (v, g)
    rng = np.random.default_rng(48)
    for nb in EXTRA_BUDGETS:
        for name, (v, g) in profiles.items():
            lags = pick(to_axis(v, g), nb); key = f"raw|{nb}|{name}"; sets[key] = lags
            extra.append(dict(key=key, family="estimator", selector=f"{name} (raw)", pool="full (336)", budget=nb, n_lags=nb, lags=" ".join(map(str, lags))))
        lags = list(range(1, nb + 1)); key = f"geom|{nb}|recent"; sets[key] = lags       # identical to the reference row
        extra.append(dict(key=key, family="geometric", selector="recent", pool="full (336)", budget=nb, n_lags=nb, lags=" ".join(map(str, lags))))
        for d in range(20):
            lags = sorted(rng.choice(np.arange(1, HORIZON + 1), nb, replace=False).tolist()); key = f"random|{nb}|{d}"; sets[key] = lags
            extra.append(dict(key=key, family="random", selector="random", pool="full (336)", budget=nb, n_lags=nb, lags=" ".join(map(str, lags))))
    print(f"  48-lag sets added for {sorted(profiles)} + the contiguous arm + 20 random draws", flush=True)
    if extra:
        L = pd.concat([L, pd.DataFrame(extra)], ignore_index=True)
    print(f"{len(sets)} lag sets", flush=True)

    ctx = load_split(a.npz, a.pred_len)
    mae, mse, lams = score_many_mse(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"],
                                    ctx["V"], ctx["Bv"], ctx["yvar"], ctx["rows"], a.pred_len, sets, a.workers)
    rows = []
    for r in L.itertuples():
        rec = dict(key=r.key, family=r.family, selector=r.selector, pool=r.pool, budget=int(r.budget),
                   n_lags=int(r.n_lags), lags=r.lags, lam=lams[r.key])
        for i, v in enumerate(VARS):
            rec[f"MAE_{v}"] = mae[r.key][i]
            rec[f"MSE_{v}"] = mse[r.key][i]
        rec["MSE_norm"] = float(np.mean(mse[r.key] / SIGMA ** 2))
        rec["MAE_norm"] = float(np.mean(mae[r.key] / SIGMA))
        rows.append(rec)
    out = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}  ({len(out)} rows)")
    ref = out[out.family == "reference"].iloc[0]
    for fam in ("estimator", "geometric"):
        q = out[(out.family == fam) & (out.budget.isin([24, 48])) & (out.pool == "full (336)")]
        for r in q.itertuples():
            print(f"  {r.selector:14s} {r.pool:13s} {r.budget:2d} lags  dMSE_norm {100*(r.MSE_norm/ref.MSE_norm-1):+.2f}%   "
                  f"dMAE_norm {100*(r.MAE_norm/ref.MAE_norm-1):+.2f}%")


if __name__ == "__main__":
    main()
