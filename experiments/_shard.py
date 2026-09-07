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

from tempo_datasets import get_system, ground_truth_matrix  # noqa: E402
from tempo import transfer_entropy, transfer_entropy_profile  # noqa: E402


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
    from tempo.baselines import estimate

    M = np.zeros((K, L))
    for k in range(1, K + 1):
        for l in range(1, L + 1):
            try:
                M[k - 1, l - 1] = estimate(method, src, tgt, k=k, l=l)
            except Exception:
                M[k - 1, l - 1] = np.nan
    return M


def matrix_timeaxis(src, tgt, K, L, epochs, seed, n_windows=8):
    """ONE fit conditioned on series time, reported as a single K x L matrix.

    The time axis yields TE(k, l, t); to stay comparable with the other arms
    -- which produce one matrix for the whole record -- the per-window matrices
    are AVERAGED over t. That average is the record-level TE, i.e. the same
    estimand the others report, computed by a model allowed to know where in
    the recording each sample sits.
    """
    import numpy as np
    from tempo.data import build_te_windows
    from tempo.estimator import TEMPO

    Y, X, Z = build_te_windows(src, tgt, k=K, l=L)
    model = TEMPO(epochs=epochs, seed=seed, series_time=True)
    model.fit(Y, X, Z, k=K, l=L)
    edges = np.linspace(0, len(Y), n_windows + 1).astype(int)
    mats = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mats.append([[model.estimate(k=k, l=l, window=(int(lo), int(hi)))
                      for l in range(1, L + 1)] for k in range(1, K + 1)])
    return np.mean(np.array(mats), axis=0)


def build(method, src, tgt, args, seed):
    if method == "tende-amortized":
        return matrix_amortized(src, tgt, args.max_k, args.max_l, args.epochs, seed)
    if method == "tende-fixed":
        return matrix_fixed(src, tgt, args.max_k, args.max_l, args.epochs, seed)
    if method == "tende-timeaxis":
        return matrix_timeaxis(src, tgt, args.max_k, args.max_l, args.epochs, seed)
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
