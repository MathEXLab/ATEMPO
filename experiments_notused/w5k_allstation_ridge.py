"""Do all-station-derived lags beat 300-station-derived lags, trained on ALL stations?

The all-station iTransformer run used a lag set selected from a 300-station
subsample and improved every variable by 2-5%. But the all-station TE profile
ranks lags differently (Spearman 0.29, 26/48 overlap at budget 48), so the
obvious question is whether we left performance on the table.

Ridge answers it in ~1 h instead of iTransformer's ~9 h, on exactly the data the
deep model trains on: all 5,672 stations, same splits, same criterion.

CAVEAT ON THE ALL-STATION PROFILE. The like-for-like fit draws per = 3 windows
per station (against 53 for the 300-station fit), and it is measurably noisier:
median boundary ramp 5.39 against 2.12, 22/25 pairs with ramp>1 against 18/25,
20.4% of all mass in the final 16 lags against 13.2%. So a loss here may reflect
the thinner per-station sampling rather than anything about station coverage.
The larger fit (n_samples 51048, per = 9) is running and this should be repeated
against it.

    python experiments/w5k_allstation_ridge.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.w5k_core import (VARS, NV, HORIZON, amortized_profile, to_axis,
                                  pick, phase_R, score_many, load_split)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("results/w5k/stations_all.npz"))
    p.add_argument("--te-300", default="results/w5k/te_h128_e150")
    p.add_argument("--te-all", default="results/w5k/te_all_like")
    p.add_argument("--budgets", type=int, nargs="+", default=[24, 48])
    p.add_argument("--pred-len", type=int, default=168)
    p.add_argument("--stride-train", type=int, default=24,
                   help="coarser than the 300-station run: 19x the stations, so "
                        "the same stride would give 19x the rows for no gain")
    p.add_argument("--stride-eval", type=int, default=12)
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/w5k/final"))
    a = p.parse_args()

    t0 = time.time()
    ctx = load_split(a.npz, a.pred_len, a.stride_train, a.stride_eval)
    print(f"context built in {time.time()-t0:.0f}s "
          f"({ctx['X'].shape[0]} stations)\n", flush=True)

    v300, g300, n300 = amortized_profile(a.te_300)
    vall, gall, nall = amortized_profile(a.te_all)
    rng = np.random.default_rng(a.seed)

    sets, meta = {}, {}
    def add(k, lags, **kw):
        sets[k] = lags; meta[k] = dict(lags=" ".join(map(str, lags)),
                                       R=phase_R(lags), **kw)

    add("recent@48", list(range(1, 49)), selector="recent@48", budget=48)
    for nb in a.budgets:
        add(f"te300|{nb}", pick(to_axis(v300, g300), nb),
            selector="ATEMPO raw, 300-station profile", budget=nb)
        add(f"teall|{nb}", pick(to_axis(vall, gall), nb),
            selector="ATEMPO raw, all-station profile", budget=nb)
        for d in range(a.n_random):
            add(f"rand|{nb}|{d}",
                sorted(rng.choice(np.arange(1, HORIZON + 1), nb, replace=False).tolist()),
                selector="random", budget=nb)

    print(f"scoring {len(sets)} lag sets over {ctx['X'].shape[0]} stations "
          f"in one pass", flush=True)
    t0 = time.time()
    mae, lams = score_many(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"],
                           ctx["V"], ctx["Bv"], ctx["yvar"], ctx["rows"],
                           a.pred_len, sets)
    print(f"  scored in {time.time()-t0:.0f}s\n", flush=True)

    rows = [dict(key=k, **meta[k], lam=lams[k],
                 **{f"MAE_{v}": mae[k][i] for i, v in enumerate(VARS)})
            for k in sets]
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "allstation_ridge.csv", index=False)

    rnd = df[df.selector == "random"].groupby("budget")[
        [f"MAE_{v}" for v in VARS]].mean()
    for nb in a.budgets:
        print(f"--- budget {nb} ({nb*NV} features)")
        print(f"  {'selector':36s}{'R':>6s}" + "".join(f"{v:>11s}" for v in VARS))
        for _, r in df[(df.budget == nb) & (df.selector != "random")].iterrows():
            print(f"  {r.selector:36s}{r.R:6.2f}"
                  + "".join(f"{r['MAE_'+v]:11.3f}" for v in VARS))
        print(f"  {'random (mean of draws)':36s}{'':6s}"
              + "".join(f"{rnd.loc[nb, 'MAE_'+v]:11.3f}" for v in VARS))
        t3 = df[(df.budget == nb) & (df.key.str.startswith("te300"))]
        ta = df[(df.budget == nb) & (df.key.str.startswith("teall"))]
        if len(t3) and len(ta):
            print(f"  {'-> all-station vs 300-station':36s}{'':6s}"
                  + "".join(f"{100*(ta.iloc[0]['MAE_'+v]-t3.iloc[0]['MAE_'+v])/t3.iloc[0]['MAE_'+v]:+10.2f}%"
                            for v in VARS))
        print()
    b = df[df.selector == "recent@48"].iloc[0]
    print("reference recent@48 (240 feat): "
          + "  ".join(f"{v}={b['MAE_'+v]:.3f}" for v in VARS))
    print(f"\n-> {a.out}/allstation_ridge.csv")


if __name__ == "__main__":
    main()
