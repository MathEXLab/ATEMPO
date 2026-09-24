"""The single driver: every final WEATHER-5K result, one code path.

Reproduces all reported numbers at pred_len 168, max_k 336, all five variables,
raw and corrected, under one criterion (standardised-pooled lambda -- see
w5k_core.choose_lambda). Writes results/weather5k/ridge/*.csv; the notebook reads only
that directory and produces every figure and table from it.

NOT run here, because they are expensive and cached:
    w5k_build.py     station subsample -> stations_300.npz
    w5k_te.py        ATEMPO fits       -> results/weather5k/te_*/
    w5k_matched.py   MINE / TENDE fits -> results/weather5k/matched/
This driver consumes their outputs. Re-running it reproduces every table without
refitting any estimator.

Everything is scored through w5k_core.score_many, which solves each lag set's
weights from the Gram matrices and then makes ONE pass over the test stations
for the whole batch, rather than rebuilding the 336-lag feature block per lag
set.

    python experiments/w5k_final.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.w5k_core import (VARS, NV, HORIZON, LAMBDAS, amortized_profile,
                                  matched_profile, to_axis, rolling_median,
                                  recover_period, pick, phase_R, score_many,
                                  load_split, block, choose_lambda)

BUDGETS = [8, 12, 16, 24]


# --------------------------------------------------------------- lag families
def geometric(kind, nb, hi=HORIZON):
    """The benchmark's own construction: the most recent nb lags (contiguous)."""
    if kind == "recent":
        return list(range(1, nb + 1))
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("results/weather5k/stations_300.npz"))
    p.add_argument("--te-dir", default="results/weather5k/te_h128")
    p.add_argument("--matched-dir", default="results/weather5k/matched")
    p.add_argument("--baselines-dir", default="results/weather5k/baselines")
    p.add_argument("--pred-len", type=int, default=168)
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/weather5k/ridge"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ctx = load_split(a.npz, a.pred_len)
    rng = np.random.default_rng(a.seed)

    # ---------------------------------------------------------------- profiles
    ests = {}
    v, g, npair = amortized_profile(a.te_dir)
    ests["ATEMPO"] = dict(vals=v, grid=g, window=25, pairs=npair)
    for prefix, name, win in (("mine_full", "MINE", 25), ("tende", "TENDE", 9)):
        v2, g2, n2 = matched_profile(a.matched_dir, prefix)
        if v2 is not None:
            ests[name] = dict(vals=v2, grid=g2, window=win, pairs=n2)

    # Classical / neural baselines from w5k_baselines_sweep.py, in the same
    # schema. They are selectors here, judged on forecast error -- how cleanly
    # a profile recovers the diurnal period is a diagnostic, not the objective.
    # NPEET sits on the 67-point grid (a kNN CMI conditioned on 360 dimensions
    # is degenerate at large k), so it can only select from those candidates and
    # is not comparable to the full-pool arms.
    # window is the rolling-median width for the detrend switch: 25 on the full
    # 336-point grid, 9 on the 67-point one, where 25 would span a third of the
    # candidates. ccmi/njee sit on the 67-point grid for the same reason npeet
    # does; dtw is swept on the full grid, so it is the only one of the three
    # that can enter the full-pool arm (the len(grid) == HORIZON guard below).
    for prefix, name, win in (("liang", "Liang", 25),
                              ("pcmi", "PCMI", 25), ("npeet", "NPEET", 9),
                              ("ccmi", "CCMI", 9), ("njee", "NJEE", 9),
                              ("dtw", "DTW", 25)):
        v2, g2, n2 = matched_profile(a.baselines_dir, prefix)
        if v2 is not None:
            ests[name] = dict(vals=v2, grid=g2, window=win, pairs=n2)

    # --------------------------------------------------- period, per estimator
    prow = []
    for name, e in ests.items():
        P, r24, _ = recover_period(e["vals"], e["grid"])
        P0, r0, _ = recover_period(e["vals"], e["grid"], drop_boundary=0)
        e["period"] = P
        prow.append(dict(estimator=name, pairs=e["pairs"], n_lags=len(e["grid"]),
                         period=P, rank_24h=r24,
                         period_with_artefact=P0, rank_24h_with_artefact=r0))
        print(f"  {name:7s} own period {P}h (24h rank {r24}); "
              f"artefact band kept: {P0}h (rank {r0})", flush=True)
    pd.DataFrame(prow).to_csv(a.out / "period.csv", index=False)

    # ------------------------------------------------------------------- ramp
    kg = np.array(json.load(open(f"{a.matched_dir}/config_tende.json"))["k_grid"])
    mid = [n for n, k in enumerate(kg) if 150 <= k <= 300]
    ramp = lambda d: float(np.mean(d[-4:]) / (np.mean(np.abs(d[mid])) + 1e-12))
    rrow = []
    for d_, lab in (("results/weather5k/te_h128", "ATEMPO h128"),
                    ("results/weather5k/te_h256", "ATEMPO h256")):
        for f in sorted(glob.glob(f"{d_}/te_*.npz")):
            z = np.load(f)
            c = z["global_kl"][:HORIZON, 3][kg - 1]
            rrow.append(dict(estimator=lab, source=str(z["source"]),
                             target=str(z["target"]),
                             ramp=ramp(np.diff(c, prepend=0.0))))
    for meth, lab in (("tende", "TENDE"), ("mine", "MINE")):
        for f in sorted(glob.glob(f"{a.matched_dir}/{meth}_[A-Z]*.npz")):
            r = float(np.load(f)["ramp"])
            if not np.isfinite(r):
                continue
            nm = Path(f).name.replace(f"{meth}_", "").replace(".npz", "")
            src, tgt = nm.split("_to_")
            rrow.append(dict(estimator=lab, source=src, target=tgt, ramp=r))
    pd.DataFrame(rrow).to_csv(a.out / "ramp.csv", index=False)
    print(f"  ramp: {len(rrow)} pairs", flush=True)

    # ------------------------------------------------- assemble every lag set
    sets, meta = {}, {}

    def add(key, lags, **kw):
        sets[key] = lags
        meta[key] = dict(lags=" ".join(map(str, lags)), n_lags=len(lags), **kw)

    add("reference|48|recent@48", list(range(1, 49)),
        family="reference", selector="recent@48", budget=48, pool="full (336)")

    for nb in BUDGETS:
        for kind in ("recent",):
            add(f"geom|{nb}|{kind}", geometric(kind, nb),
                family="geometric", selector=kind, budget=nb, pool="full (336)")
        for d in range(a.n_random):
            add(f"random|{nb}|{d}",
                sorted(rng.choice(np.arange(1, HORIZON + 1), nb, replace=False).tolist()),
                family="random", selector="random", budget=nb, pool="full (336)")
        # raw rankings -- the main table uses these only
        for name, e in ests.items():
            if len(e["grid"]) == HORIZON:
                add(f"raw|{nb}|{name}", pick(to_axis(e["vals"], e["grid"]), nb),
                    family="estimator", selector=f"{name} (raw)", budget=nb,
                    pool="full (336)")

    # matched-pool arm: TENDE exists only on its 67-point designed grid, so all
    # three estimators are restricted to it and given their own random null
    tend_grid = ests["TENDE"]["grid"] if "TENDE" in ests else None
    if tend_grid is not None:
        for nb in BUDGETS:
            for name, e in ests.items():
                sel = np.isin(e["grid"], tend_grid)
                add(f"m_raw|{nb}|{name}",
                    pick(to_axis(e["vals"][sel], tend_grid), nb),
                    family="estimator", selector=f"{name} (raw)", budget=nb,
                    pool="matched (67)")
            for d in range(a.n_random):
                add(f"m_random|{nb}|{d}",
                    sorted(rng.choice(tend_grid, nb, replace=False).tolist()),
                    family="random", selector="random", budget=nb,
                    pool="matched (67)")

    # ablation: the three corrections as independent switches, each estimator
    # using the period recovered from ITS OWN profile
    for name, e in ests.items():
        P, win = e["period"], e["window"]
        exc = to_axis(e["vals"] - rolling_median(e["vals"], win), e["grid"])
        raw = to_axis(e["vals"], e["grid"])
        for nb in BUDGETS:
            sep = max(1, P // nb)
            for dt, an, ph in itertools.product([0, 1], repeat=3):
                tag = f"{'D' if dt else '-'}{'A' if an else '-'}{'P' if ph else '-'}"
                lags = pick(exc if dt else raw, nb, anchor=3 if an else 0,
                            min_phase_sep=sep if ph else 0, period=P)
                add(f"abl|{nb}|{name}|{tag}", lags, family="ablation",
                    selector=f"{name} {tag}", budget=nb, pool="full (336)",
                    estimator=name, switches=tag, detrend=bool(dt),
                    anchor=bool(an), phase=bool(ph), period=P,
                    R=phase_R(lags, P),
                    n_boundary=sum(1 for l in lags if l > HORIZON - 16),
                    n_adjacent=sum(1 for x, y in zip(lags, lags[1:]) if y - x == 1))

    # ------------------------------------------------------------------ score
    print(f"\nscoring {len(sets)} lag sets in one station pass", flush=True)
    mae, lams = score_many(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"],
                           ctx["V"], ctx["Bv"], ctx["yvar"], ctx["rows"],
                           a.pred_len, sets)

    rows = [dict(key=k, **meta[k], lam=lams[k],
                 **{f"MAE_{v}": mae[k][i] for i, v in enumerate(VARS)})
            for k in sets]

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "all_lagsets.csv", index=False)

    # random arms collapse to mean and SD across draws
    rnd = (df[df.family == "random"]
           .groupby(["pool", "budget"])[[f"MAE_{v}" for v in VARS]]
           .agg(["mean", "std"]))
    rnd.columns = [f"{'MAE' if b=='mean' else 'SD'}_{a_.replace('MAE_','')}"
                   for a_, b in rnd.columns]
    rnd.reset_index().assign(selector="random", family="random"
                             ).to_csv(a.out / "random.csv", index=False)

    for fam, name in (("ablation", "ablation"), ("estimator", "estimators"),
                      ("geometric", "geometric"), ("reference", "reference")):
        sub = df[df.family == fam]
        if len(sub):
            sub.to_csv(a.out / f"{name}.csv", index=False)
            print(f"  -> {name}.csv ({len(sub)} rows)", flush=True)
    print(f"\n-> {a.out}/  ({len(df)} lag sets)")


if __name__ == "__main__":
    main()
