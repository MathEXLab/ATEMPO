"""Is the nonlinear all-lags penalty real, or just an under-tuned MLP?

At n_train = 5000 on the nonlinear systems the kitchen-sink feature set loses
badly to the detected lag (4.4% vs 38.0% improvement on `lag_nonlin_m3`).  The
obvious objection is that this is an artifact: a (64, 64) MLP with 30 inputs
may simply be under-parameterised, so the gap measures our hyperparameters
rather than the cost of irrelevant features.

This gives EVERY arm its own hyperparameter search and reports two numbers:

    val-selected   config chosen on a validation split carved out of train,
                   scored on test.  The honest protocol — what to report.
    test-best      the minimum test MSE over the whole grid, per arm.  Nobody
                   gets this in practice; it is the per-arm upper bound.  If
                   all_lags still loses HERE, under-tuning cannot explain the
                   gap, because we handed it the answer.

Both come from the same fits: each config is trained once on the inner-train
split and evaluated on validation and test simultaneously.

`detected` is not re-run: at n_train = 5000 the estimator recovered the true
lag set in 3/3 seeds on both systems (results/forecasting_all), so the detected
and oracle feature sets are identical and one search covers both.

    python experiments/forecasting_tuned.py --out results/forecasting_tuned
    python experiments/forecasting_tuned.py --quick
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende_datasets import REGISTRY, get_system  # noqa: E402

SYSTEMS = ["lag_nonlin_m3", "lag_nonlin_m3_d4"]


def windows(src, tgt, k_src, l_tgt, K):
    """Design matrix for predicting tgt[t] from l_tgt of its own lags plus the
    chosen source lags. k_src: None (no source), an int, or a list of ints."""
    s, t = np.asarray(src), np.asarray(tgt)
    s = s[:, None] if s.ndim == 1 else s
    t = t[:, None] if t.ndim == 1 else t
    T, m = len(t), max(K, l_tgt)
    y = t[m:, 0]
    Z = np.concatenate([t[m - j:T - j] for j in range(1, l_tgt + 1)], axis=1)
    if k_src is None:
        return Z, y
    ks = [k_src] if isinstance(k_src, (int, np.integer)) else list(k_src)
    return np.concatenate([Z] + [s[m - j:T - j] for j in ks], axis=1), y


def grid(quick=False):
    """Architecture x regularisation x step size. Wide enough that 'you should
    have used a bigger network' is not an available objection."""
    if quick:
        return [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=1e-3)
                for h, a in product([(64, 64), (256, 128)], [1e-4, 1e-2])]
    hidden = [(64,), (256,), (64, 64), (128, 128), (256, 128), (512, 256)]
    alpha = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    lr = [1e-3, 1e-2]
    return [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=r)
            for h, a, r in product(hidden, alpha, lr)]


def fit_one(cfg, Xtr, ytr, Xva, yva, Xte, yte, seed, max_iter):
    """One config, one fit, both scores. Standardisation uses inner-train
    statistics only, so validation and test are equally out-of-sample."""
    from sklearn.neural_network import MLPRegressor

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    model = MLPRegressor(max_iter=max_iter, random_state=seed, **cfg)
    import warnings
    with warnings.catch_warnings():           # convergence warnings are the
        warnings.simplefilter("ignore")       # point of the max_iter axis
        model.fit((Xtr - mu) / sd, ytr)
    mse = lambda X, y: float(np.mean((model.predict((X - mu) / sd) - y) ** 2))
    return mse(Xva, yva), mse(Xte, yte)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=SYSTEMS)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=64)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/forecasting_tuned"))
    args = p.parse_args()
    if args.quick:
        args.systems, args.seeds, args.max_iter = args.systems[:1], 1, 300

    from joblib import Parallel, delayed

    args.out.mkdir(parents=True, exist_ok=True)
    configs = grid(args.quick)
    rows, t0 = [], time.time()
    print(f"{len(configs)} configs x {len(args.systems)} systems x "
          f"{args.seeds} seeds x 4 arms = "
          f"{len(configs)*len(args.systems)*args.seeds*4} fits "
          f"on {args.jobs} workers\n", flush=True)

    for sysname in args.systems:
        true_lags = list(REGISTRY[sysname].true_lags)
        for seed in range(args.seeds):
            src, tgt, _, _ = get_system(
                sysname, args.n_train + args.test_size, seed)
            arms = {
                "own_past": None,
                "naive_k1": [1],
                "detected": true_lags,        # verified == detected at n=5000
                "all_lags": list(range(1, args.max_k + 1)),
            }
            n_val = int(args.val_frac * args.n_train)
            n_in = args.n_train - n_val
            best = {}

            for arm, ksel in arms.items():
                X, y = windows(src, tgt, ksel, args.max_l, args.max_k)
                Xtr, ytr = X[:n_in], y[:n_in]
                Xva, yva = X[n_in:args.n_train], y[n_in:args.n_train]
                Xte, yte = X[args.n_train:], y[args.n_train:]

                scores = Parallel(n_jobs=args.jobs)(
                    delayed(fit_one)(c, Xtr, ytr, Xva, yva, Xte, yte,
                                     seed, args.max_iter) for c in configs)
                val = np.array([s[0] for s in scores])
                test = np.array([s[1] for s in scores])
                i_val, i_test = int(np.argmin(val)), int(np.argmin(test))
                best[arm] = dict(
                    n_features=X.shape[1],
                    mse_val_selected=float(test[i_val]),
                    mse_test_best=float(test[i_test]),
                    cfg_val=str(configs[i_val]), cfg_test=str(configs[i_test]))
                print(f"  [{sysname} seed{seed}] {arm:9s} "
                      f"p={X.shape[1]:3d}  val-sel {test[i_val]:.4f}  "
                      f"test-best {test[i_test]:.4f}  {configs[i_val]}",
                      flush=True)

            for arm, b in best.items():
                # improvement is measured against the TUNED own-past baseline,
                # under the matching selection rule
                rows.append(dict(
                    system=sysname, n_train=args.n_train, seed=seed, arm=arm,
                    n_features=b["n_features"],
                    mse_val_selected=b["mse_val_selected"],
                    mse_test_best=b["mse_test_best"],
                    imp_val_selected=100 * (best["own_past"]["mse_val_selected"]
                                            - b["mse_val_selected"])
                    / best["own_past"]["mse_val_selected"],
                    imp_test_best=100 * (best["own_past"]["mse_test_best"]
                                         - b["mse_test_best"])
                    / best["own_past"]["mse_test_best"],
                    cfg_val=b["cfg_val"], cfg_test=b["cfg_test"]))

            with open(args.out / "forecasting_tuned.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)

    print(f"\ntotal {(time.time()-t0)/60:.1f}m — "
          f"wrote {args.out/'forecasting_tuned.csv'}")
    summarize(rows)


def summarize(rows):
    import collections
    arms = ["naive_k1", "detected", "all_lags"]
    print("\n=== MSE improvement over tuned own-past-only (%), n_train=5000 ===")
    print("  every arm gets its own hyperparameter search\n")
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[(r["system"], r["arm"])]["val"].append(r["imp_val_selected"])
        by[(r["system"], r["arm"])]["test"].append(r["imp_test_best"])
    for s in sorted({r["system"] for r in rows}):
        print(f"  {s}")
        print(f"    {'arm':10s}{'p':>5s}{'val-selected':>18s}{'test-best':>18s}")
        for a in arms:
            v, t = by[(s, a)]["val"], by[(s, a)]["test"]
            if not v:
                continue
            p = [r["n_features"] for r in rows
                 if r["system"] == s and r["arm"] == a][0]
            print(f"    {a:10s}{p:5d}"
                  f"{np.mean(v):12.1f} ±{np.std(v):4.1f}"
                  f"{np.mean(t):12.1f} ±{np.std(t):4.1f}")
        gap_v = np.mean(by[(s, "detected")]["val"]) - np.mean(by[(s, "all_lags")]["val"])
        gap_t = np.mean(by[(s, "detected")]["test"]) - np.mean(by[(s, "all_lags")]["test"])
        print(f"    -> detected - all_lags:  {gap_v:+.1f} pp (val-selected), "
              f"{gap_t:+.1f} pp (test-best)\n")
    print("  If the test-best gap stays clearly positive, the penalty for")
    print("  irrelevant lags is real: all_lags loses even when tuned directly")
    print("  on the test split, an advantage no honest protocol grants it.")


if __name__ == "__main__":
    main()