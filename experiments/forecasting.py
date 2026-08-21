"""Downstream test: does knowing the causal lag improve forecasting?

Predict the target's next value from its own past plus some choice of source
lags, and compare feature-selection strategies:

    own_past      target history only — no source at all
    naive_k1      the default choice: source at lag 1
    detected      the lag OUR estimator finds, fitted on the TRAINING SPLIT ONLY
    all_lags      every source lag 1..K (the kitchen sink)
    oracle        the true planted delay

`detected` versus `oracle` is the question that matters: if they match, lag
discovery is as good as knowing the answer; where they diverge, the gap is the
cost of having to estimate it. Detection never sees the test split, so the
comparison is honest.

    python experiments/forecasting.py --out results/forecasting
    python experiments/forecasting.py --quick
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende import transfer_entropy_profile  # noqa: E402
from tende.metrics import detect_lags  # noqa: E402
from tende_datasets import REGISTRY, get_system  # noqa: E402

SYSTEMS = ["lag_linear_m3", "lag_linear_m3_d4", "lag_linear_two", "lag_linear_spread",
           "lag_linear_weak", "lag_multisource", "lag_nonlin_m3", "lag_nonlin_m3_d4"]


def windows(src, tgt, k_src, l_tgt, K, src_cols=None):
    """Design matrix for predicting tgt[t] from l_tgt of its own lags plus the
    chosen source lags. k_src: None (no source), an int, or a list of ints.
    src_cols: restrict to these source columns (for systems where only one of
    several candidate sources is causal); None uses all of them."""
    s, t = np.asarray(src), np.asarray(tgt)
    s = s[:, None] if s.ndim == 1 else s
    t = t[:, None] if t.ndim == 1 else t
    if src_cols is not None:
        s = s[:, list(src_cols)]
    T, m = len(t), max(K, l_tgt)
    y = t[m:, 0]
    Z = np.concatenate([t[m - j:T - j] for j in range(1, l_tgt + 1)], axis=1)
    if k_src is None:
        X = Z
    else:
        ks = [k_src] if isinstance(k_src, (int, np.integer)) else list(k_src)
        X = np.concatenate([Z] + [s[m - j:T - j] for j in ks], axis=1)
    return X, y


def fit_predict(Xtr, ytr, Xte, yte, kind, seed):
    """Ridge for linear systems, a small MLP for nonlinear ones."""
    if kind == "linear":
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=1.0)
    else:
        from sklearn.neural_network import MLPRegressor
        model = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=800,
                             random_state=seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    model.fit((Xtr - mu) / sd, ytr)
    return float(np.mean((model.predict((Xte - mu) / sd) - yte) ** 2))


def detect_on_train(src_tr, tgt_tr, K, L, epochs, seed):
    """Run the amortized estimator on the TRAINING data ONLY and read off the
    detected lag SET. Returns (lags or None, the TE profile).

    The whole set matters, not just its first element: where the effect is
    spread over several delays a single lag cannot recover the full benefit.
    """
    M = transfer_entropy_profile(src_tr, tgt_tr, max_k=K, max_l=L,
                                 epochs=epochs, seed=seed)
    found = detect_lags(M)
    return (found if found else None), M


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    p.add_argument("--train-sizes", type=int, nargs="+", default=[200, 1000, 5000])
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/forecasting"))
    args = p.parse_args()
    if args.quick:
        args.systems, args.train_sizes, args.seeds, args.epochs = \
            args.systems[:2], [200, 1000], 1, 40

    args.out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()

    for sysname in args.systems:
        kind = REGISTRY[sysname].family          # linear | nonlinear
        true_lags = list(REGISTRY[sysname].true_lags)
        for n_train in args.train_sizes:
            for seed in range(args.seeds):
                src, tgt, _, _ = get_system(sysname, n_train + args.test_size, seed)
                s_tr, t_tr = np.asarray(src)[:n_train], np.asarray(tgt)[:n_train]

                td = time.time()
                detected, _ = detect_on_train(s_tr, t_tr, args.max_k, args.max_l,
                                              args.epochs, seed)
                detect_s = time.time() - td

                causal_col = REGISTRY[sysname].causal_source_col
                arms = {
                    "own_past": (None, None),
                    "naive_k1": (1, None),
                    "detected": (detected, None),        # the full detected set
                    "all_lags": (list(range(1, args.max_k + 1)), None),
                    "oracle": (true_lags, None),         # right lag, all sources
                }
                if causal_col is not None:
                    # ceiling: the right lag AND the right source
                    arms["oracle_source"] = (true_lags, [causal_col])
                mses = {}
                for arm, (ksel, cols) in arms.items():
                    if arm == "detected" and ksel is None:
                        mses[arm] = np.nan          # nothing detected on train
                        continue
                    X, y = windows(src, tgt, ksel, args.max_l, args.max_k, cols)
                    Xtr, ytr = X[:n_train], y[:n_train]
                    Xte, yte = X[n_train:], y[n_train:]
                    mses[arm] = fit_predict(Xtr, ytr, Xte, yte, kind, seed)

                base = mses["own_past"]
                for arm, mse in mses.items():
                    rows.append(dict(
                        system=sysname, family=kind, n_train=n_train, seed=seed,
                        arm=arm, mse=mse,
                        improvement_pct=(100 * (base - mse) / base
                                         if np.isfinite(mse) else np.nan),
                        detected_lag=";".join(map(str, detected)) if detected else "",
                        true_lag=";".join(map(str, true_lags)),
                        detection_correct=bool(detected == sorted(true_lags)),
                        detect_s=detect_s))
                ok = "OK " if detected == sorted(true_lags) else "MISS"
                print(f"[{sysname:18s} n={n_train:5d} seed{seed}] detected "
                      f"{str(detected) if detected else 'none':>10} "
                      f"(true {true_lags}) {ok}"
                      f"  own {mses['own_past']:.4f} | naive "
                      f"{100*(base-mses['naive_k1'])/base:+5.1f}% | detected "
                      f"{100*(base-mses['detected'])/base:+5.1f}% | all "
                      f"{100*(base-mses['all_lags'])/base:+5.1f}% | oracle "
                      f"{100*(base-mses['oracle'])/base:+5.1f}%", flush=True)

                with open(args.out / "forecasting.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)

    print(f"\ntotal {(time.time()-t0)/60:.0f}m — wrote {args.out/'forecasting.csv'}")
    summarize(rows)


def summarize(rows):
    import collections
    print("\n=== mean MSE improvement over own-past-only (higher is better) ===")
    arms = ["naive_k1", "detected", "all_lags", "oracle"]
    by = collections.defaultdict(list)
    for r in rows:
        if r["arm"] in arms:
            by[(r["system"], r["n_train"], r["arm"])].append(r["improvement_pct"])
    systems = sorted({r["system"] for r in rows})
    sizes = sorted({r["n_train"] for r in rows})
    for s in systems:
        print(f"\n  {s}")
        print(f"    {'n_train':>8s}" + "".join(f"{a:>12s}" for a in arms))
        for n in sizes:
            cells = []
            for a in arms:
                v = by.get((s, n, a), [])
                v = [x for x in v if np.isfinite(x)]
                cells.append(f"{np.mean(v):+11.1f}%" if v else f"{'-':>12s}")
            print(f"    {n:>8d}" + "".join(cells))
    det = [r for r in rows if r["arm"] == "detected"]
    hit = np.mean([r["detection_correct"] for r in det])
    print(f"\n  lag detected correctly in {100*hit:.0f}% of runs")
    for n in sizes:
        d = [r["detection_correct"] for r in det if r["n_train"] == n]
        print(f"    n_train={n:5d}: {100*np.mean(d):3.0f}%")


if __name__ == "__main__":
    main()