"""TE(k, l, t) on real climate data, from ONE fit.

§11 shows the S2S ranking recovered at three window widths -- but each of those
is a separate refit, giving 2-3 points in time. The contribution of the time
axis is that ONE fit yields TE(k, l, t) at whatever resolution you ask for, so
this evaluates the same fit at 24 points across 1979-2025.

What to expect, stated first: §S2S established that the lag structure here is
BROAD-BAND -- TE(k) rises monotonically to k=8 with no peak, because the polar
vortex influences US temperature across weeks 1-6 continuously rather than at
one delay. So the time axis should reveal variation in coupling STRENGTH over
the record (ENSO phase, decadal variability), not a lag that moves. A moving
peak would be the surprise, not the expectation.

    python experiments/s2s_timeaxis.py --features u10_60n epo ao nino34
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", nargs="+",
                   default=["u10_60n", "epo", "ao", "nino34"])
    p.add_argument("--target", default="t2m_east_us_anom")
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--n-windows", type=int, default=24)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/s2s_timeaxis"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from experiments.s2s import load
    from tempo.data import build_te_windows
    from tempo.estimator import TEMPO

    df = load(freq="7D", detrend=True)
    dates = df.index
    print(f"{len(df)} weekly steps, {dates[0].date()} .. {dates[-1].date()}")
    print(f"target {args.target}; {args.n_windows} time points from ONE fit each\n")

    rows = []
    for feat in args.features:
        src, tgt = df[feat].values, df[args.target].values
        Y, X, Z = build_te_windows(src, tgt, k=args.max_k, l=args.max_l)
        off = len(src) - len(Y)
        t0 = time.time()
        model = TEMPO(epochs=args.epochs, seed=args.seed, series_time=True)
        model.fit(Y, X, Z, k=args.max_k, l=args.max_l)
        fit_min = (time.time() - t0) / 60

        edges = np.linspace(0, len(Y), args.n_windows + 1).astype(int)
        for w, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            centre = dates[(lo + hi) // 2 + off]
            for k in range(1, args.max_k + 1):
                for l in range(1, args.max_l + 1):
                    rows.append(dict(
                        feature=feat, target=args.target, window=w,
                        centre=centre.date().isoformat(), year=centre.year,
                        k=k, l=l,
                        te=float(model.estimate(k=k, l=l, window=(int(lo), int(hi)))),
                        n_weeks=hi - lo, fit_minutes=round(fit_min, 2)))
        prof = (pd.DataFrame([r for r in rows if r["feature"] == feat])
                .pivot_table(index="k", values="te", aggfunc="mean"))
        print(f"  {feat:10s} fit {fit_min:4.1f} min -> {args.n_windows} time points x "
              f"{args.max_k*args.max_l} cells   mean TE(k) "
              + " ".join(f"{v:.3f}" for v in prof.te.values), flush=True)
        with open(args.out / "s2s_timeaxis.csv", "w", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_.writeheader(); w_.writerows(rows)
    print(f"\n  wrote {args.out}/s2s_timeaxis.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
