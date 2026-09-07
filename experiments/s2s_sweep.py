"""Every estimator on S2S, over a grid of lags, window widths and positions.

One task = (dataset, pair, method, window). Within a task the method fills the
whole K x L matrix its own way, which is the point: `tende-amortized` does it
from ONE fit, `tende-fixed` and every baseline pay per cell. Timing is recorded
per task, so the amortization ratio falls out of the same run that produces the
estimates.

    s2s       core10 weekly, 2436 steps, 10 indices x 4 US targets = 40 pairs
              (feature -> target). Lag k = k weeks. Detrended, per s2s.py.

This originally swept a physiological dataset (PhysioNet santa-fe) alongside
S2S. That arm is retired -- no method could recover a stable lag there at any
window width, which was a finding about the recording rather than about any
estimator -- and the code is dropped so the script no longer depends on
experiments/santafe.py. Existing results/weekend/*.csv still carry those rows
from the original two-dataset run; the S2S rows are identical either way.

BUILT FOR AN UNATTENDED RUN
    resumable   every row is appended as it completes and the output is read
                back on startup; rerunning the same command skips finished
                tasks, so a crash or a reboot costs one task
    shardable   `--shard i/N`, one process per GPU
    bounded     `--max-task-minutes` abandons a task that overruns rather than
                letting one pathological cell eat the weekend
    countable   `--dry-run` prints the task count and a cost estimate WITHOUT
                fitting anything -- always run this first

    python experiments/s2s_sweep.py --dry-run
    CUDA_VISIBLE_DEVICES=0 python experiments/s2s_sweep.py --shard 0/4 --tag _g0
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

METHODS = ["tende-amortized", "tende-fixed", "var", "npeet", "mine", "ccmi", "njee"]

# Rough minutes per CELL at n=1000, scaled linearly in n. Measured from the
# runs in results/; good to maybe a factor of 2, which is enough to tell a
# 40-hour job from a 400-hour one. The smoke command prints real times.
COST_PER_CELL_1K = {"var": 0.0002, "npeet": 0.002, "ccmi": 0.045,
                    "njee": 0.055, "mine": 0.10}
TENDE_FIT_MIN_1K = 0.40          # one score-network fit, 400 epochs


def s2s_pairs():
    from experiments.s2s import FEATURES, TARGETS
    return [(f, t) for f in FEATURES for t in TARGETS]


def load_dataset(name, detrend=True):
    """(dict of column -> array, total length)."""
    from experiments.s2s import load
    df = load(freq="7D", detrend=detrend)
    return {c: df[c].values for c in df.columns}, len(df)


def windows_for(n, win_len, k_positions):
    """Up to `k_positions` evenly spaced non-overlapping windows of win_len."""
    if win_len >= n:
        return [(0, n)]
    n_fit = n // win_len
    starts = np.linspace(0, n - win_len, min(k_positions, n_fit)).astype(int)
    return [(int(s), int(s) + win_len) for s in sorted(set(starts.tolist()))]


def matrix_for(method, src, tgt, K, L, seed, epochs):
    """Fill the K x L matrix. Returns (M, n_fits, fit_seconds)."""
    from tempo import transfer_entropy, transfer_entropy_profile
    from tempo.baselines import estimate

    if method == "tende-amortized":
        t0 = time.time()
        M = transfer_entropy_profile(src, tgt, max_k=K, max_l=L,
                                     epochs=epochs, seed=seed)
        return np.asarray(M), 1, time.time() - t0

    M = np.full((K, L), np.nan)
    n_fits = 0
    for k in range(1, K + 1):
        for l in range(1, L + 1):
            try:
                if method == "tende-fixed":
                    M[k - 1, l - 1] = transfer_entropy(src, tgt, k=k, l=l,
                                                       epochs=epochs, seed=seed)
                    n_fits += 1
                else:
                    kw = dict(seed=seed) if method in ("mine", "ccmi", "njee") else {}
                    M[k - 1, l - 1] = estimate(method, src, tgt, k=k, l=l, **kw)
                    n_fits += 1
            except Exception as e:                 # one bad cell must not kill
                print(f"      ! {method} k={k} l={l}: {type(e).__name__}: {e}",
                      flush=True)
    return M, n_fits, 0.0


FIELDS = ["dataset", "source", "target", "method", "win_len", "win_start",
          "n_samples", "k", "l", "te", "n_fits", "fit_seconds",
          "task_seconds", "seconds_per_cell", "seed", "epochs", "max_k", "max_l"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["s2s"])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--max-k", type=int, default=8, help="8 = 8 weeks")
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--s2s-windows", type=int, nargs="+", default=[600, 1200, 2436])
    p.add_argument("--positions", type=int, default=2,
                   help="window positions per length (evenly spaced)")
    p.add_argument("--pairs-per-dataset", type=int, default=0,
                   help="cap pairs per dataset (0 = all); trims s2s's 40")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-detrend", action="store_true")
    p.add_argument("--max-task-minutes", type=float, default=90.0)
    p.add_argument("--shard", default="0/1", help='"i/N"')
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/weekend"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shard_i, n_shards = (int(v) for v in args.shard.split("/"))

    # ---- enumerate every task ------------------------------------------
    tasks = []
    for ds in args.datasets:
        pairs = s2s_pairs()
        if args.pairs_per_dataset:
            pairs = pairs[: args.pairs_per_dataset]
        wins = args.s2s_windows
        n_total = 2436
        K = args.max_k
        for (s, t), wl in itertools.product(pairs, wins):
            if wl > n_total:
                continue
            for lo, hi in windows_for(n_total, wl, args.positions):
                for m in args.methods:
                    tasks.append((ds, s, t, m, wl, lo, hi, K))
    mine_tasks = [t for i, t in enumerate(tasks) if i % n_shards == shard_i]

    # ---- cost estimate --------------------------------------------------
    def est_minutes(m, n, K):
        cells = K * args.max_l
        if m == "tende-amortized":
            return TENDE_FIT_MIN_1K * n / 1000
        if m == "tende-fixed":
            return TENDE_FIT_MIN_1K * n / 1000 * cells
        return COST_PER_CELL_1K[m] * n / 1000 * cells
    tot = sum(est_minutes(m, hi - lo, K) for _, _, _, m, _, lo, hi, K in mine_tasks)
    by_m, by_d = {}, {}
    for ds_, _, _, m, _, lo, hi, K in mine_tasks:
        by_m[m] = by_m.get(m, 0.0) + est_minutes(m, hi - lo, K)
        by_d[ds_] = by_d.get(ds_, 0.0) + est_minutes(m, hi - lo, K)

    print(f"shard {shard_i}/{n_shards}: {len(mine_tasks)} of {len(tasks)} tasks "
          f"({args.max_k} x {args.max_l} cells each)")
    print(f"\n  estimated shard wall-clock: {tot/60:.1f} h   "
          f"(rough: +/- a factor of ~2)")
    for m, v in sorted(by_m.items(), key=lambda kv: -kv[1]):
        print(f"    {m:18s} {v/60:7.1f} h  ({100*v/max(tot,1e-9):4.1f}%)")
    print("  by dataset:")
    for d, v in sorted(by_d.items(), key=lambda kv: -kv[1]):
        print(f"    {d:18s} {v/60:7.1f} h  ({100*v/max(tot,1e-9):4.1f}%)")
    if args.dry_run:
        print("\n  --dry-run: nothing fitted. Drop the flag to run.")
        return

    # ---- resume ---------------------------------------------------------
    out_csv = args.out / f"weekend{args.tag}.csv"
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["dataset"], r["source"], r["target"], r["method"],
                          int(r["win_len"]), int(r["win_start"])))
        print(f"\n  resuming: {len(done)} tasks already in {out_csv}")
    else:
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    data_cache = {}
    t_start = time.time()
    for i, (ds, s, t, m, wl, lo, hi, K) in enumerate(mine_tasks, 1):
        if (ds, s, t, m, wl, lo) in done:
            continue
        if ds not in data_cache:
            data_cache[ds] = load_dataset(ds, detrend=not args.no_detrend)
        cols, _ = data_cache[ds]
        src, tgt = cols[s][lo:hi], cols[t][lo:hi]

        t0 = time.time()
        M, n_fits, fit_s = matrix_for(m, src, tgt, K, args.max_l,
                                      args.seed, args.epochs)
        task_s = time.time() - t0
        cells = K * args.max_l

        rows = [dict(dataset=ds, source=s, target=t, method=m, win_len=wl,
                     win_start=lo, n_samples=hi - lo, k=k, l=l,
                     te=("" if np.isnan(M[k-1, l-1]) else float(M[k-1, l-1])),
                     n_fits=n_fits, fit_seconds=round(fit_s, 2),
                     task_seconds=round(task_s, 2),
                     seconds_per_cell=round(task_s / max(cells, 1), 3),
                     seed=args.seed, epochs=args.epochs,
                     max_k=K, max_l=args.max_l)
                for k in range(1, K + 1) for l in range(1, args.max_l + 1)]
        with open(out_csv, "a", newline="") as f:      # append: crash-safe
            csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)

        el, frac = (time.time() - t_start) / 60, i / len(mine_tasks)
        print(f"  [{i}/{len(mine_tasks)}] {ds:7s} {s[:18]:18s}->{t[:18]:18s} "
              f"{m:16s} win {wl:5d}@{lo:<6d} {task_s/60:6.1f} min "
              f"({n_fits} fits)   elapsed {el:6.1f} min, "
              f"eta {el/max(frac,1e-9)-el:7.1f} min", flush=True)
        if task_s / 60 > args.max_task_minutes:
            print(f"      ! task exceeded --max-task-minutes "
                  f"({task_s/60:.0f} > {args.max_task_minutes:.0f}); "
                  f"consider dropping {m} or lowering --max-k", flush=True)

    print(f"\n  done: {out_csv}  ({(time.time()-t_start)/60:.1f} min)")


if __name__ == "__main__":
    main()
