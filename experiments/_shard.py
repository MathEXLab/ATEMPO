"""One benchmark shard: build the TE(k, l) matrix for one (system, seed) with
a given set of methods. Invoked by run_benchmark.py, one process per GPU.

Writes <out>/matrices.json holding, per method, the estimated matrix in both
directions, the analytic ground truth, and the wall-clock cost — plus
<out>/data.npz with the exact series the estimators saw, for inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende_datasets import get_system, ground_truth_matrix  # noqa: E402
from tende import transfer_entropy, transfer_entropy_profile  # noqa: E402


def matrix_amortized(src, tgt, K, L, epochs, seed):
    """One fit; every cell answered by forward passes."""
    return transfer_entropy_profile(src, tgt, max_k=K, max_l=L,
                                    epochs=epochs, seed=seed)


def matrix_fixed(src, tgt, K, L, epochs, seed):
    """The published method: retrain for every cell."""
    M = np.zeros((K, L))
    for k in range(1, K + 1):
        for l in range(1, L + 1):
            M[k - 1, l - 1] = transfer_entropy(src, tgt, k=k, l=l,
                                               epochs=epochs, seed=seed)
    return M


def matrix_baseline(method, src, tgt, K, L):
    from tende.baselines import estimate

    M = np.zeros((K, L))
    for k in range(1, K + 1):
        for l in range(1, L + 1):
            try:
                M[k - 1, l - 1] = estimate(method, src, tgt, k=k, l=l)
            except Exception:
                M[k - 1, l - 1] = np.nan
    return M


def build(method, src, tgt, args, seed):
    if method == "tende-amortized":
        return matrix_amortized(src, tgt, args.max_k, args.max_l, args.epochs, seed)
    if method == "tende-fixed":
        return matrix_fixed(src, tgt, args.max_k, args.max_l, args.epochs, seed)
    return matrix_baseline(method, src, tgt, args.max_k, args.max_l)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--samples", type=int, default=10_000)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    src, tgt, _, true_lags = get_system(args.system, args.samples, args.seed)
    M_gt = ground_truth_matrix(args.system, args.max_k, args.max_l)
    np.savez_compressed(args.out / "data.npz", src=np.asarray(src),
                        tgt=np.asarray(tgt), M_gt=M_gt,
                        true_lags=np.array(true_lags, dtype=int))

    records = []
    for method in args.methods:
        t0 = time.time()
        try:
            M_xy = build(method, src, tgt, args, args.seed)
            M_yx = build(method, tgt, src, args, args.seed)
        except Exception as exc:
            print(f"  {method} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        rec = dict(system=args.system, method=method, seed=args.seed,
                   max_k=args.max_k, max_l=args.max_l, samples=args.samples,
                   epochs=args.epochs, runtime_s=time.time() - t0,
                   true_lags=true_lags, M_xy=M_xy.tolist(),
                   M_yx=M_yx.tolist(), M_gt=M_gt.tolist())
        records.append(rec)
        print(f"[{args.system} {method}] {rec['runtime_s']:6.0f}s  "
              f"rmse={np.sqrt(((M_xy - M_gt) ** 2).mean()):.4f}", flush=True)
        with open(args.out / "matrices.json", "w") as f:
            json.dump(records, f, indent=2)


if __name__ == "__main__":
    main()
