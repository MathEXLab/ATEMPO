"""Which estimators can track a lag that CHANGES over time?

Ours conditions the score network on series time, so ONE fit yields TE(k, l, t)
(SUMMARY §4.16c). No baseline has that; their only route to a time-varying lag
is to REFIT on every window. `ATEMPO lag only (per-window)` is included to separate the two
things being compared -- being TENDE, and being time-conditioned.

Three systems, each 8000 samples in 8 non-overlapping windows:

    switch   delay 2 for the first half, 5 for the second
    drift    delay drifts linearly 2 -> 5 across the record
    null     delay 3 EVERYWHERE -- the model must report no change. Inventing
             variation here is the dangerous failure, because on real data
             nothing would catch it.

Each method returns a detected lag per window (argmax of the marginal gain over
k = 1..max_k), scored against the truth at that window's centre.

    python experiments/timevarying_baselines.py --systems switch --methods var npeet
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atempo_datasets.lagged import lagged_linear_gaussian_system  # noqa: E402

N, BX, BY, C = 8000, 0.8, 0.4, 0.5
# liang and pcmi are the two cheapest here (a full matrix in well under a
# second), so there is no reason to leave them out of the time-varying runs.
# `detect_window` reads the lag off `marginal_gains`, which is exactly right
# for them: both accumulate over lags, so the gain IS their per-lag value.
BASELINES = ["npeet", "mine", "ccmi", "njee", "liang", "pcmi", "dtw"]


def make(system, seed=0):
    """(src, tgt, truth_fn) for one of the three time-varying systems."""
    if system == "null":
        x, y = lagged_linear_gaussian_system(N, couplings={3: C}, by=BY, seed=seed)
        return y, x, (lambda c: 3)
    if system == "switch":
        x1, y1 = lagged_linear_gaussian_system(N // 2, couplings={2: C}, by=BY, seed=seed)
        x2, y2 = lagged_linear_gaussian_system(N // 2, couplings={5: C}, by=BY, seed=seed + 1)
        return (np.concatenate([y1, y2]), np.concatenate([x1, x2]),
                lambda c: 2 if c < N // 2 else 5)
    r = np.random.default_rng(seed)                       # drift
    burn, tot = 200, N + 200
    y, x = np.zeros(tot), np.zeros(tot)
    ey, ex = r.normal(0, np.sqrt(0.2), tot), r.normal(0, np.sqrt(0.2), tot)
    for t in range(1, tot):
        frac = min(max(0.0, t - burn) / max(N - 1, 1), 1.0)
        m = int(round(2 + 3 * frac))
        y[t] = BY * y[t - 1] + ey[t]
        x[t] = BX * x[t - 1] + ex[t] + (C * y[t - m] if t - m >= 0 else 0.0)
    return y[burn:], x[burn:], (lambda c: int(round(2 + 3 * c / (N - 1))))


def detect_window(method, src, tgt, max_k, max_l, seed):
    """Detected lag in ONE window: argmax of the marginal gain over k."""
    from atempo import transfer_entropy_profile
    from atempo.baselines import estimate
    from atempo.metrics import marginal_gains

    if method == "ATEMPO lag only (per-window)":                       # amortized, no time axis
        M = transfer_entropy_profile(src, tgt, max_k=max_k, max_l=max_l,
                                     epochs=400, seed=seed)
    elif method == "TENDE":
        # the PUBLISHED method under the same constraint: one fit per (k, l)
        # cell AND per window, so max_k*max_l fits on this window's rows alone.
        # 16x the fits of ATEMPO lag only (per-window) on exactly the same data.
        from atempo import transfer_entropy
        M = np.array([[transfer_entropy(src, tgt, k=k, l=l, epochs=400, seed=seed)
                       for l in range(1, max_l + 1)]
                      for k in range(1, max_k + 1)])
    else:                                                 # baseline: one fit per cell
        kw = dict(seed=seed) if method in ("mine", "ccmi", "njee") else {}
        M = np.array([[estimate(method, src, tgt, k=k, l=l, **kw)
                       for l in range(1, max_l + 1)]
                      for k in range(1, max_k + 1)])
    d = marginal_gains(M).mean(axis=1)
    return int(np.argmax(d)) + 1, d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=["switch", "drift", "null"])
    p.add_argument("--methods", nargs="+", default=BASELINES + ["ATEMPO lag only (per-window)"])
    p.add_argument("--n-windows", type=int, default=8)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--max-l", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/synthetic/timevarying"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for system in args.systems:
        src, tgt, truth = make(system, args.seed)
        edges = np.linspace(0, len(src), args.n_windows + 1).astype(int)
        for method in args.methods:
            t0, ks = time.time(), []
            for w in range(args.n_windows):
                lo, hi = int(edges[w]), int(edges[w + 1])
                c = (lo + hi) // 2
                k, d = detect_window(method, src[lo:hi], tgt[lo:hi],
                                     args.max_k, args.max_l, args.seed)
                ks.append(k)
                rows.append(dict(system=system, method=method, window=w,
                                 centre=c, true=truth(c), k_hat=k,
                                 correct=k == truth(c),
                                 dte=";".join(f"{v:.5f}" for v in d)))
            hits = sum(r["correct"] for r in rows if r["system"] == system
                       and r["method"] == method)
            print(f"  {system:7s} {method:16s} {hits}/{args.n_windows}  "
                  f"lags {ks}  sd {np.std(ks):.2f}  "
                  f"({(time.time()-t0)/60:.1f} min, {args.n_windows} refits)",
                  flush=True)
            with open(args.out / f"tv{args.tag}.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
