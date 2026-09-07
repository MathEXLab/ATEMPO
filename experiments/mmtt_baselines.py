"""Which estimators are SHIFT-EQUIVARIANT on MMTT-Bench?

§9b established the strongest direction test we have: plant a known lag,
re-detect it, and regress the detected lag on the planted one. The SLOPE says
what the estimator is actually tracking.

    slope ~ +1   the detected lag follows the planted lag -- the estimator is
                 reading the real text -> signal relation
    slope ~  0   detection is unrelated to the planting. Either the estimator
                 finds nothing, or it locks onto something else (its own
                 in-sample floor, the target's autocorrelation) that the shift
                 does not move

A method can look good on a single planted lag by accident -- guessing k=1
scores 1/4 when the planted lag happens to be 1. It cannot fake a slope of +1
across six different plantings. That is why this is the comparison worth
running across the whole baseline field rather than a per-lag accuracy table.

Two conditions, both needed:
    correct    the text genuinely describes the next step. Want slope +1.
    shuffled   the same text permuted in time (the SOURCE is permuted, never
               the target -- see mmtt-bench.py). Want slope 0. A method with a
               positive slope HERE is reporting structure that is not there.

Everything downstream of loading is imported from mmtt-bench.py, so the
encoding, dimension reduction, alignment and dither are identical to §9 and the
numbers are directly comparable.

    CUDA_VISIBLE_DEVICES=0 python experiments/mmtt_baselines.py --shard 0/4 --tag _g0
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# mmtt-bench.py has a hyphen, so it cannot be imported by name
_spec = importlib.util.spec_from_file_location("mmtt_bench",
                                               ROOT / "experiments/mmtt-bench.py")
mb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mb)

METHODS = ["tende-amortized", "tende-fixed", "var", "npeet", "mine", "ccmi", "njee"]


def matrix_for(method, src, tgt, K, L, seed, epochs):
    from tempo import transfer_entropy, transfer_entropy_profile
    from tempo.baselines import estimate
    if method == "tende-amortized":
        return np.asarray(transfer_entropy_profile(src, tgt, max_k=K, max_l=L,
                                                   epochs=epochs, seed=seed))
    M = np.full((K, L), np.nan)
    for k in range(1, K + 1):
        for l in range(1, L + 1):
            try:
                if method == "tende-fixed":
                    M[k-1, l-1] = transfer_entropy(src, tgt, k=k, l=l,
                                                   epochs=epochs, seed=seed)
                else:
                    kw = dict(seed=seed) if method in ("mine","ccmi","njee") else {}
                    M[k-1, l-1] = estimate(method, src, tgt, k=k, l=l, **kw)
            except Exception as e:
                print(f"      ! {method} k={k} l={l}: {type(e).__name__}: {e}",
                      flush=True)
    return M


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--conditions", nargs="+", default=["correct", "shuffled"])
    p.add_argument("--lags", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--dim", type=int, default=4, help="§9: recovery 1.00 at dim 4")
    p.add_argument("--dither", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--encoder", default=mb.DEFAULT_ENCODER)
    p.add_argument("--reverse", action="store_true", help="signal -> text")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/mmtt_baselines"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shard_i, n_shards = (int(v) for v in args.shard.split("/"))

    from tempo.metrics import marginal_gains

    y, texts, _ = mb.load_series()
    tasks = [(c, m) for c in args.conditions for m in args.methods]
    mine_t = [t for i, t in enumerate(tasks) if i % n_shards == shard_i]
    print(f"shard {shard_i}/{n_shards}: {len(mine_t)} (condition, method) tasks; "
          f"lags {args.lags} x {args.seeds} seeds\n", flush=True)

    csv_path = args.out / f"mmtt_bl{args.tag}.csv"
    rows, emb_cache, t0 = [], {}, time.time()
    for cond, method in mine_t:
        if cond not in emb_cache:
            base = texts["correct"] if cond == "shuffled" else texts[cond]
            emb_cache[cond] = mb.encode(base, args.encoder)
        emb_full = emb_cache[cond]
        for lag in args.lags:
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed)
                E = mb.reduce_dim(emb_full, args.dim, seed=seed)
                src, tgt = mb.align(E, y, lag)
                tgt = tgt + rng.normal(0.0, args.dither, len(tgt))
                if args.reverse:
                    src, tgt = tgt, src
                if cond == "shuffled":
                    src = src[rng.permutation(len(src))]   # SOURCE, never target
                ts = time.time()
                M = matrix_for(method, src, tgt, args.max_k, args.max_l,
                               seed, args.epochs)
                dte = marginal_gains(M).mean(axis=1)
                k_hat = int(np.nanargmax(dte)) + 1
                rows.append(dict(
                    condition=cond, method=method, planted_lag=lag, seed=seed,
                    direction="signal->text" if args.reverse else "text->signal",
                    k_hat=k_hat, correct=bool(k_hat == lag),
                    te_max=float(np.nanmax(M)), dte_peak=float(dte[k_hat-1]),
                    seconds=round(time.time()-ts, 1),
                    dte=";".join(f"{v:.5f}" for v in dte),
                    n=len(tgt), dim=args.dim, dither=args.dither))
                print(f"  {cond:9s} {method:16s} lag={lag} s{seed}: "
                      f"k_hat={k_hat} {'OK ' if k_hat==lag else 'MISS'} "
                      f"({time.time()-ts:.0f}s)", flush=True)
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)
    print(f"\n  {(time.time()-t0)/60:.0f} min -> {csv_path}")


if __name__ == "__main__":
    main()
