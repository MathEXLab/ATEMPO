"""Does BETTER lag detection actually produce a BETTER forecast?

§10b ranks estimators by how accurately they recover a planted delay. That is
an intrinsic score. This asks the downstream question with the SAME field of
estimators: let each one detect the lag on the training split, feed its answer
to one shared forecaster, and compare out-of-sample error.

    detection  every method builds its own TE(k, l) matrix on TRAIN ONLY and
               reports argmax of the marginal gain -- exactly the §10b
               procedure, so the detected lags are comparable to that table
    forecast   one shared ridge/MLP, features = the target's own past PLUS the
               source at whichever lags that method selected. Only the selected
               lags differ between arms.

Reference arms that need no detection at all, because they bound the claim:

    oracle          the true lag -- the ceiling any detector is chasing
    full_lookback   every source lag 1..K. Needs no knowledge whatsoever, and
                    with enough data it is hard to beat: the irrelevant lags
                    just get coefficients near zero. Lag knowledge buys
                    PARSIMONY, so its advantage should appear at small
                    n_train and shrink as n grows.
    random          a random lag, same feature count -- the cost of guessing

WHAT THIS SHOULD SHOW, written down before running it
    On the mean-coupled systems everything should tie: SUMMARY §5.2 records
    that every delay planted in the conditional mean is recoverable by plain
    OLS, so `var` finds it and the forecast cannot separate the methods.
    The mean-blind systems (`lag_sq_m20`, `lag_vol_m20`) are the test -- OLS
    returns 26/26/21 there while TE finds 20. If the forecast gap does NOT
    open up there, the detection advantage does not cash out downstream and
    the honest report is that it does not.

    CUDA_VISIBLE_DEVICES=0 python experiments/lag_to_forecast.py --shard 0/4 --tag _g0
    python experiments/lag_to_forecast.py --dry-run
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

from tempo_datasets import REGISTRY, get_system  # noqa: E402

METHODS = ["tende-amortized", "var", "npeet", "mine", "ccmi", "njee", "ols"]
SYSTEMS = ["lag_linear_m3", "lag_linear_m20", "lag_sq_m20", "lag_vol_m20"]
REFERENCE = ["oracle", "full_lookback", "random"]
# rough minutes per CELL at n=1000, from results/ -- for --dry-run only
COST_1K = {"var": .0002, "npeet": .002, "ccmi": .045, "njee": .055, "mine": .10}


def detect(method, src, tgt, K, L, seed, epochs):
    """Lag(s) chosen by one method, TRAIN DATA ONLY."""
    from tempo.metrics import marginal_gains
    if method == "ols":
        from tempo.baselines import ols_select_lags
        lags, _ = ols_select_lags(src, tgt, max_k=K, l=L, alpha=0.05)
        return lags or [1]
    if method == "tende-amortized":
        from tempo import transfer_entropy_profile
        M = transfer_entropy_profile(src, tgt, max_k=K, max_l=L,
                                     epochs=epochs, seed=seed)
    else:
        from tempo.baselines import estimate
        M = np.full((K, L), np.nan)
        for k in range(1, K + 1):
            for l in range(1, L + 1):
                try:
                    kw = dict(seed=seed) if method in ("mine","ccmi","njee") else {}
                    M[k-1, l-1] = estimate(method, src, tgt, k=k, l=l, **kw)
                except Exception:
                    pass
    return [int(np.nanargmax(marginal_gains(np.asarray(M)).mean(axis=1))) + 1]


def build(src, tgt, lags, l_own, K):
    """Design matrix: target's own past + source at `lags`. Row t predicts y_t."""
    src = np.asarray(src); src = src.reshape(len(src), -1)
    lo = max(K, l_own) + 1
    X, y = [], []
    for t in range(lo, len(tgt)):
        v = [tgt[t - j] for j in range(1, l_own + 1)]
        for k in lags:
            v += list(src[t - k])
        X.append(v); y.append(tgt[t])
    return np.array(X), np.array(y)


def fit_score(Xtr, ytr, Xva, yva, Xte, yte, seed):
    """Config chosen on validation, reported on test. Standardise on train."""
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B, C = (Xtr-mu)/sd, (Xva-mu)/sd, (Xte-mu)/sd
    best = None
    for kind, p in ([("ridge", a) for a in (0.01, 0.1, 1., 10., 100.)] +
                    [("mlp", h) for h in ((32,), (64, 32))]):
        m = (Ridge(alpha=p) if kind == "ridge" else
             MLPRegressor(hidden_layer_sizes=p, max_iter=1200,
                          random_state=seed, early_stopping=True))
        m.fit(A, ytr)
        v = float(np.mean((m.predict(B) - yva) ** 2))
        if best is None or v < best[0]:
            best = (v, float(np.mean((m.predict(C) - yte) ** 2)), (kind, p))
    return best[1], best[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=SYSTEMS)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--n-train", type=int, nargs="+", default=[500, 1000, 2500, 5000])
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=30, help="must exceed the longest delay")
    p.add_argument("--max-l", type=int, default=2)
    p.add_argument("--l-own", type=int, default=3)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/lag_to_forecast"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    si, ns = (int(v) for v in args.shard.split("/"))

    tasks = [t for i, t in enumerate(product(args.systems, args.n_train,
                                             range(args.seeds), args.methods))
             if i % ns == si]
    cells = args.max_k * args.max_l
    est = sum(COST_1K.get(m, 0) * cells * n / 1000 +
              (0.4 * n / 1000 if m == "tende-amortized" else 0)
              for _, n, _, m in tasks)
    print(f"shard {si}/{ns}: {len(tasks)} detection runs, {cells} cells each")
    print(f"  estimated detection time: {est/60:.1f} h (+/- ~2x)\n")
    if args.dry_run:
        return

    rows = []
    for sysname, n_tr, seed, method in tasks:
        K = args.max_k
        true_lags = sorted(REGISTRY[sysname].true_lags)
        src, tgt, _, _ = get_system(sysname, n_tr + args.test_size, seed)
        # detection sees ONLY the training portion
        t0 = time.time()
        lags = detect(method, np.asarray(src)[:n_tr], np.asarray(tgt)[:n_tr],
                      K, args.max_l, seed, args.epochs)
        det_s = time.time() - t0

        arms = {method: lags}
        if method == args.methods[0]:          # reference arms once per cell
            rng = np.random.default_rng(seed)
            arms["oracle"] = true_lags
            arms["full_lookback"] = list(range(1, K + 1))
            arms["random"] = [int(rng.integers(1, K + 1))]

        for arm, use in arms.items():
            X, y = build(src, tgt, use, args.l_own, K)
            n_val = int(args.val_frac * n_tr)
            n_in = max(n_tr - n_val - (max(K, args.l_own) + 1), 10)
            Xtr, ytr = X[:n_in], y[:n_in]
            Xva, yva = X[n_in:n_in + n_val], y[n_in:n_in + n_val]
            Xte, yte = X[-args.test_size:], y[-args.test_size:]
            mse, cfg = fit_score(Xtr, ytr, Xva, yva, Xte, yte, seed)
            rows.append(dict(system=sysname, family=REGISTRY[sysname].family,
                             n_train=n_tr, seed=seed, arm=arm,
                             detected=";".join(map(str, use)),
                             true_lags=";".join(map(str, true_lags)),
                             hit=bool(set(use) & set(true_lags)),
                             n_features=X.shape[1], mse=round(mse, 6),
                             r2=round(1 - mse / float(np.var(yte)), 4),
                             detect_seconds=round(det_s, 1), cfg=str(cfg)))
            print(f"  {sysname:14s} n={n_tr:5d} s{seed} {arm:16s} "
                  f"lags={str(use)[:22]:22s} hit={rows[-1]['hit']!s:5s} "
                  f"MSE {mse:.4f}", flush=True)
        with open(args.out / f"l2f{args.tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print(f"\n  wrote {args.out}/l2f{args.tag}.csv")


if __name__ == "__main__":
    main()
