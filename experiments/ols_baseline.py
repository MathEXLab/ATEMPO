"""How much of the lag-recovery result does a least-squares t-test already get?

SUMMARY §4.2 credits TENDE with 5/5 exact lag-set recovery where VAR manages
1/5 on the high-dimensional variants and NPEET 0/5. But the VAR baseline there
scores `detect_lags` over a VAR *TE matrix*, which is a weaker detector than
the obvious one: put every candidate lag in a single regression and read off
the t-statistics. This runs that stronger baseline over every system with real
lag structure, so the claim can be stated against the right comparison.

Two metrics, both reported:

    exact    the selected lag SET equals the true set (the §4.2 metric)
    top-1    the most significant lag is one of the true lags (the weaker
             claim, and the one the window experiments actually rely on)

    python experiments/ols_baseline.py --out results/ols_baseline
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende.baselines import ols_select_lags, var_select_lag  # noqa: E402
from tende_datasets import REGISTRY, get_system  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", type=Path, default=Path("results/ols_baseline"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    systems = [n for n, s in REGISTRY.items() if s.true_lags]
    rows = []
    print(f"{len(systems)} systems with lag structure, {args.seeds} seeds, "
          f"n={args.n}\n")
    print(f"  {'system':20s}{'true':>10s}{'K':>4s}{'exact':>8s}{'top-1':>8s}"
          f"  typical selection")
    for name in systems:
        true_lags = sorted(REGISTRY[name].true_lags)
        # the grid has to reach past the planted delay
        K = 30 if max(true_lags) > 6 else 6
        exact, top1, examples = [], [], []
        for seed in range(args.seeds):
            src, tgt, _, _ = get_system(name, args.n, seed)
            lags, tstat = ols_select_lags(src, tgt, max_k=K, l=args.max_l,
                                          alpha=args.alpha)
            k_top = int(np.argmax(tstat)) + 1
            exact.append(lags == true_lags)
            top1.append(k_top in true_lags)
            examples.append(lags)
            rows.append(dict(system=name, seed=seed, max_k=K,
                             true_lags=";".join(map(str, true_lags)),
                             selected=";".join(map(str, lags)),
                             top_lag=k_top, exact=lags == true_lags,
                             top1=k_top in true_lags,
                             n_selected=len(lags)))
        ex = examples[0] if len(examples[0]) <= 6 else \
            f"{examples[0][:5]}...({len(examples[0])})"
        print(f"  {name:20s}{str(true_lags):>10s}{K:4d}"
              f"{f'{sum(exact)}/{len(exact)}':>8s}{f'{sum(top1)}/{len(top1)}':>8s}"
              f"  {ex}")

    with open(args.out / "ols_baseline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    ex = np.mean([r["exact"] for r in rows])
    t1 = np.mean([r["top1"] for r in rows])
    print(f"\n  overall: exact {100*ex:.0f}%, top-1 {100*t1:.0f}% "
          f"({len(rows)} runs)")
    blind = [r for r in rows if r["system"] in ("lag_sq_m20", "lag_vol_m20")]
    if blind:
        print(f"  mean-blind systems only: exact "
              f"{100*np.mean([r['exact'] for r in blind]):.0f}%, top-1 "
              f"{100*np.mean([r['top1'] for r in blind]):.0f}% "
              f"({len(blind)} runs)")
    print(f"\n  wrote {args.out/'ols_baseline.csv'}")


if __name__ == "__main__":
    main()
