"""Forecast with lags that were ALREADY detected -- no detection is re-run here.

WHY THIS EXISTS. results/window_breakdown holds the detection rates for 12
methods x 3 systems x 4 window counts, and those numbers are written up and
frozen. timevarying_forecast.py cannot reuse them: it re-detects internally
(~9 h on 4 GPUs) and, worse, detects on its own independent realisation, so
the detection event behind its `detect_acc` is NOT the one in the write-up.
Correlating a rate from one detection event against an MSE from another adds
noise that has nothing to do with the question.

So detection is read off disk and only the forecast is computed. Cost drops
from ~9 h of GPU to a few minutes of ridge.

    RECOVERING THE SEQUENCES. window_breakdown originally saved only
    correct/total/rate -- the per-window lag sequence was thrown away, and MSE
    depends on WHICH wrong lag a window picked, not merely that it was wrong.
    window_breakdown.py now also writes `detected`; re-running it reproduces
    the stored rates bit-for-bit (verified: liang 1/8, 2/16, 6/32, 11/64 and
    pcmi 8/8, 16/16, 26/32, 25/64 on switch_sq), so the write-up is unchanged
    and only the sequence is new information.

    NO LEAK. Detection ran on seed 0's realisation. Forecasting therefore runs
    on INDEPENDENT realisations (seeds 500+) of the same process. The lag
    schedule is identical across seeds -- the switch is at the midpoint either
    way -- so a seed-0 lag sequence is exactly as applicable to seed 500's
    series, while no detector ever saw the data it is scored on. This is
    timevarying_forecast's protocol with the roles reversed, and it grants no
    method an advantage: all of them are transferred the same way.

    WINDOW EDGES. The baselines cut edges over len(src) = 8000; the
    time-conditioned arms cut over len(Y) = 8000 - (k + l), so their windows
    sit up to 10 samples (0.1% of a window at 64 windows) from where they are
    reapplied here. Too small to move an MSE, but it is an approximation.

    python experiments/tv_forecast_from_lags.py --systems switch_sq switch_sq_wk
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.window_breakdown import build as wb_build, N as WB_N  # noqa: E402


def true_lag(i, blk):
    """The planted source lag at row i: 2 and 5 alternate every blk rows."""
    return 2 if (i // blk) % 2 == 0 else 5


def design(x, y, arm, blk, lags_by_row, K, l_own=3):
    """Regression rows for one forecasting arm.

    Every arm sees the target's own last l_own values. `pooled_both` adds both
    planted lags, `full_lookback` adds all K source lags, and any other arm adds
    the single source lag that was detected for that row.
    """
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


def load_detection(patterns):
    """{(system, method, n_windows): [k_hat per window]} from window_breakdown."""
    det, skipped = {}, set()
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if not r.get("detected"):
                        skipped.add(f)          # pre-patch file, rate only
                        continue
                    ks = [int(v) for v in r["detected"].split(";")]
                    # 0 marks a window too short to have been scored at all;
                    # fall back to lag 1, which is what timevarying_forecast
                    # does for the same case.
                    ks = [k if k > 0 else 1 for k in ks]
                    sysname = r.get("system", "switch")
                    det[(sysname, r["method"], int(r["n_windows"]))] = ks
    if skipped:
        print(f"  note: {len(skipped)} file(s) have no `detected` column "
              f"(pre-patch); re-run window_breakdown.py to recover them:")
        for f in sorted(skipped):
            print(f"      {f}")
    return det


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # window_breakdown_lags, NOT window_breakdown: the frozen files carry only
    # correct/total/rate, so pointing here by default fails with "no detection
    # rows with a `detected` column" -- which is exactly what it did overnight.
    p.add_argument("--detect-glob", nargs="+",
                   default=["results/window_breakdown_lags/*.csv"])
    p.add_argument("--systems", nargs="+", default=["switch_sq", "switch_sq_wk", "switch"])
    p.add_argument("--seeds", type=int, default=3, help="forecast realisations")
    p.add_argument("--seed-offset", type=int, default=500,
                   help="forecast seeds are offset from the detection seed (0)")
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/tv_forecast_fromlags"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    K = args.max_k

    det = load_detection(args.detect_glob)
    if not det:
        raise SystemExit("no detection rows with a `detected` column -- "
                         "re-run experiments/window_breakdown.py first")
    keys = sorted(k for k in det if k[0] in args.systems)
    print(f"{len(keys)} (system, method, n_windows) cells x {args.seeds} seeds\n",
          flush=True)

    rows, ref_done = [], set()
    for sysname in args.systems:
        for seed in range(args.seeds):
            fseed = seed + args.seed_offset
            src, tgt = wb_build(fseed, sysname)    # INDEPENDENT of detection
            blk = WB_N // 2
            truth = np.array([true_lag(i, blk) for i in range(len(tgt))])

            for arm in ("oracle_local", "pooled_both", "full_lookback"):
                if (sysname, arm, seed) in ref_done:
                    continue
                ref_done.add((sysname, arm, seed))
                lbr = truth if arm == "oracle_local" else None
                X, yy, idx = design(src, tgt, arm, blk, lbr, K)
                f = (idx % blk) / blk
                tr, va, te = f < 0.70, (f >= 0.70) & (f < 0.85), f >= 0.85
                mse, _ = fit_score(X[tr], yy[tr], X[va], yy[va], X[te], yy[te], seed)
                rows.append(dict(system=sysname, method=arm, arm=arm, n_windows=0,
                                 win_len=0, seed=seed, detect_rate="",
                                 detected="", mse=round(mse, 6),
                                 n_features=X.shape[1]))
                print(f"  {sysname:13s} s{seed} {arm:16s} MSE {mse:.4f}", flush=True)

            for (s_, meth, nw) in keys:
                if s_ != sysname:
                    continue
                lags = det[(s_, meth, nw)]
                edges = np.linspace(0, len(tgt), nw + 1).astype(int)
                lags_by_row = np.ones(len(tgt), dtype=int)
                for (lo, hi), kk in zip(zip(edges[:-1], edges[1:]), lags):
                    lags_by_row[lo:hi] = kk
                win_true = [int(np.bincount(truth[lo:hi]).argmax())
                            for lo, hi in zip(edges[:-1], edges[1:])]
                rate = float(np.mean([a == b for a, b in zip(lags, win_true)]))

                X, yy, idx = design(src, tgt, meth, blk, lags_by_row, K)
                f = (idx % blk) / blk
                tr, va, te = f < 0.70, (f >= 0.70) & (f < 0.85), f >= 0.85
                mse, _ = fit_score(X[tr], yy[tr], X[va], yy[va], X[te], yy[te], seed)
                rows.append(dict(system=sysname, method=meth, arm=meth, n_windows=nw,
                                 win_len=len(tgt) // nw, seed=seed,
                                 detect_rate=round(rate, 6),
                                 detected=";".join(map(str, lags)),
                                 mse=round(mse, 6), n_features=X.shape[1]))
                print(f"  {sysname:13s} s{seed} {meth:16s} {nw:3d}w  "
                      f"MSE {mse:.4f}  det {rate:.3f}", flush=True)
            with open(args.out / f"tvf_fl{args.tag}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    print(f"\n  wrote {args.out}/tvf_fl{args.tag}.csv  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
