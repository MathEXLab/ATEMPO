"""Does a lag that MOVES in time cash out as forecast skill?

The feasibility check (results/tv_forecast/feasibility) established the gap
this experiment is trying to fill: on the mean-blind switching system,

    oracle_local   0.0952   knowing which lag is live at each moment
    pooled_both    0.5109   both candidate lags in the design matrix -- 5.37x
    full_lookback  0.5325   every lag 1..8                          -- 5.59x

`pooled_both` gets the right FEATURES but fixed COEFFICIENTS: it cannot know
which of x_{t-2}, x_{t-5} is live, so it fits a compromise and is wrong in both
regimes. Knowing WHEN is information no static feature set encodes, and
`TE(k, l, t)` is the only thing here that supplies it.

    tende-timeaxis   ONE fit on the training rows, conditioned on series time;
                     each window's lag read off by evaluating at that time. The
                     per-window sample count never limits the FIT.
    everything else  refit on each window's training rows -- the only route
                     without time conditioning. As windows shrink these drop
                     below the detection floor (SS4.8), which is what cost
                     tende-amortized 0.966 vs oracle 0.155 at n=500 in
                     lag_to_forecast.

PROTOCOL
    The delay alternates 2/5 every N/4 steps, so both regimes appear in train,
    val and test. Splits are chronological WITHIN each block (train < 0.70 of
    the block, val to 0.85, test after), so no future leaks backwards.

    Detection runs on an INDEPENDENT REALISATION of the same process (a
    different noise seed, the same lag schedule) and the resulting per-window
    lags are applied to the forecasting series. This is what a deployment
    looks like -- learn the lag structure from one recording, use it on
    another -- and it removes a confound that a within-series split cannot:
    restricting detection to training rows leaves any window lying entirely
    in the held-out region with NOTHING to fit on, so it silently falls back
    to lag 1. At 16+ windows that hit a fixed 25% of rows regardless of
    method, which swamped the comparison. Detecting on separate data gives
    every window its full sample count and grants no method an advantage,
    since all of them see the same detection series.

    python experiments/timevarying_forecast.py --windows 8 16 32 64
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.lag_to_forecast import fit_score  # noqa: E402

N, C_SQ = 8000, 0.80


def build(seed=0, blocks=4):
    """Mean-blind squared coupling, delay alternating 2/5 across `blocks`."""
    r = np.random.default_rng(seed)
    burn, tot = 200, N + 200
    x = r.normal(size=tot); eps = r.normal(0.0, 0.3, tot); y = np.zeros(tot)
    blk = N // blocks
    for t in range(1, tot):
        m = 2 if (((t - burn) // blk) % 2 == 0) else 5
        drive = C_SQ * (x[t - m] ** 2 - 1.0) if t - m >= 0 else 0.0
        y[t] = 0.5 * y[t - 1] + drive + eps[t]
    return x[burn:], y[burn:], blk


def true_lag(i, blk):
    return 2 if (i // blk) % 2 == 0 else 5


def detect_local(method, src, tgt, edges, K, L, seed, epochs):
    """Detected lag per window on the DETECTION series (all of its rows).

    tende-timeaxis fits once over the whole series with series-time
    conditioning; every other method refits on each window's rows.
    """
    from tempo.metrics import marginal_gains
    out = []

    if method == "tende-timeaxis":
        from tempo.data import build_te_windows
        from tempo.estimator import TEMPO
        Y, X, Z = build_te_windows(src, tgt, k=K, l=L)
        off = len(src) - len(Y)
        idx = np.arange(len(Y)) + off                 # original time of each row
        ts = (idx / max(len(src) - 1, 1)).astype(np.float32)
        model = TEMPO(epochs=epochs, seed=seed, series_time=True)
        model.fit(Y, X, Z, k=K, l=L, t_series=ts)
        kept = idx                                    # ascending, so contiguous
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = np.where((kept >= lo) & (kept < hi))[0]
            if len(sel) < K + L + 5:
                out.append(1); continue
            M = np.array([[model.estimate(k=k, l=l,
                                          window=(int(sel[0]), int(sel[-1]) + 1),
                                          at_time=float(ts[sel].mean()))
                           for l in range(1, L + 1)] for k in range(1, K + 1)])
            out.append(int(np.argmax(marginal_gains(M).mean(axis=1))) + 1)
        return out

    from experiments.timevarying_baselines import detect_window
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi - lo < K + L + 5:
            out.append(1); continue
        k_hat, _ = detect_window(method, src[lo:hi], tgt[lo:hi], K, L, seed)
        out.append(int(k_hat))
    return out


def design(x, y, arm, blk, lags_by_row, K, l_own=3):
    rows, ys, idx = [], [], []
    for t in range(K + l_own + 1, len(y)):
        v = [y[t - j] for j in range(1, l_own + 1)]
        if arm == "pooled_both":
            v += [x[t - 2], x[t - 5]]
        elif arm == "full_lookback":
            v += [x[t - k] for k in range(1, K + 1)]
        else:                                   # one column, lag varies with t
            v += [x[t - lags_by_row[t]]]
        rows.append(v); ys.append(y[t]); idx.append(t)
    return np.array(rows), np.array(ys), np.array(idx)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+",
                   default=["tende-timeaxis", "tende-perwindow", "npeet", "mine", "var"])
    p.add_argument("--windows", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--max-l", type=int, default=2)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/tv_forecast"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    si, ns = (int(v) for v in args.shard.split("/"))
    K, L = args.max_k, args.max_l

    tasks = [(m, nw, s) for m in args.methods for nw in args.windows
             for s in range(args.seeds)]
    tasks = [t for i, t in enumerate(tasks) if i % ns == si]
    print(f"shard {si}/{ns}: {len(tasks)} (method, windows, seed) tasks\n", flush=True)

    rows = []
    static_done = set()
    for method, nw, seed in tasks:
        x, y, blk = build(seed)                       # forecasting series
        xd, yd, _ = build(seed + 500)                 # INDEPENDENT detection series
        edges = np.linspace(0, len(y), nw + 1).astype(int)

        t0 = time.time()
        lags = detect_local(method, xd, yd, edges, K, L, seed, args.epochs)
        det_min = (time.time() - t0) / 60
        # broadcast the per-window lag to every row it covers
        lags_by_row = np.ones(len(y), dtype=int)
        for (lo, hi), kk in zip(zip(edges[:-1], edges[1:]), lags):
            lags_by_row[lo:hi] = kk
        truth = np.array([true_lag(i, blk) for i in range(len(y))])
        win_true = [int(np.bincount(truth[lo:hi]).argmax())
                    for lo, hi in zip(edges[:-1], edges[1:])]
        acc = float(np.mean([a == b for a, b in zip(lags, win_true)]))

        arms = {method: lags_by_row}
        if seed == 0 or True:                       # reference arms per seed
            arms["oracle_local"] = truth
        for arm, lbr in list(arms.items()) + [("pooled_both", None),
                                              ("full_lookback", None)]:
            if arm in ("pooled_both", "full_lookback"):
                key = (arm, seed)
                if key in static_done:
                    continue
                static_done.add(key)
            if arm == "oracle_local" and ("oracle_local", seed, nw) in static_done:
                continue
            X, yy, idx = design(x, y, arm, blk, lbr, K)
            f = (idx % blk) / blk
            tr, va, te = f < 0.70, (f >= 0.70) & (f < 0.85), f >= 0.85
            mse, cfg = fit_score(X[tr], yy[tr], X[va], yy[va], X[te], yy[te], seed)
            rows.append(dict(method=method, arm=arm, n_windows=nw,
                             win_len=len(y) // nw, seed=seed,
                             detect_acc=acc if arm == method else "",
                             detected=";".join(map(str, lags)) if arm == method else "",
                             mse=round(mse, 6), n_features=X.shape[1],
                             detect_minutes=round(det_min, 2) if arm == method else ""))
            print(f"  {method:16s} {nw:3d}w s{seed} {arm:16s} "
                  f"MSE {mse:.4f}" + (f"  det {acc:.2f} ({det_min:.1f}m)"
                                      if arm == method else ""), flush=True)
        with open(args.out / f"tvf{args.tag}.csv", "w", newline="") as f_:
            w = csv.DictWriter(f_, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print(f"\n  wrote {args.out}/tvf{args.tag}.csv")


if __name__ == "__main__":
    main()
