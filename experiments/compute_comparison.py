"""Compute comparison: one amortized model vs one fixed-lag model per k.

Both approaches produce the full TE(k) profile for k = 1..max_k on the same
known-lag system (lagged linear Gaussian, coupling {3: 0.5}, b_y = 0.4, exact
ground truth per k). The amortized approach (ATEMPO, lag encoding) trains ONE
model and answers each k with forward passes; the fixed approach (TENDE) trains
one dedicated model per k. Same training recipe per model; repeated over seeds.
Reported per approach: wall-clock (train / estimate), profile RMSE against the
exact ground truth, and the detected lag.

    python experiments/compute_comparison.py           # max_k=10, 3 seeds (~3 h on one GPU)
    python experiments/compute_comparison.py --quick   # smoke settings

Writes results/compute_comparison/compute_comparison.csv (read by the notebook, 4.2).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atempo import ATEMPO, build_te_windows, transfer_entropy  # noqa: E402
from atempo_datasets import (lagged_linear_gaussian_ground_truth,  # noqa: E402
                            lagged_linear_gaussian_system)

COUPLINGS = {3: 0.5}
BY = 0.4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--max-k", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/compute_comparison"))
    args = parser.parse_args()
    if args.quick:
        args.samples, args.epochs, args.max_k, args.seeds = 2000, 30, 3, 1
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "compute_comparison.csv"

    ks = list(range(1, args.max_k + 1))
    gt = np.array([lagged_linear_gaussian_ground_truth(k, 1, couplings=COUPLINGS, by=BY)[1] for k in ks])
    print(f"ground truth TE(k): {np.round(gt, 4).tolist()}\n")
    rows: list[dict] = []

    def checkpoint():
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    for seed in range(args.seeds):
        x, y = lagged_linear_gaussian_system(args.samples, couplings=COUPLINGS, by=BY, seed=seed)

        # ---- amortized: one model, every k answered by forward passes ----
        Y, X, Z = build_te_windows(y, x, k=args.max_k, l=1)
        model = ATEMPO(epochs=args.epochs)
        t0 = time.time()
        model.fit(Y, X, Z, k=args.max_k, l=1)
        t_train_am = time.time() - t0
        t0 = time.time()
        te_am = np.array([model.estimate(k=k, l=1) for k in ks])
        t_est_am = time.time() - t0
        rows.append(dict(seed=seed, approach="amortized", n_models=1,
                         train_s=t_train_am, estimate_s=t_est_am, total_s=t_train_am + t_est_am,
                         rmse=float(np.sqrt(np.mean((te_am - gt) ** 2))),
                         argmax_dte=int(np.argmax(np.diff(te_am, prepend=0.0))) + 1,
                         profile=";".join(f"{v:.4f}" for v in te_am)))
        checkpoint()
        print(f"seed {seed} amortized: train {t_train_am:.0f}s + estimate {t_est_am:.0f}s, "
              f"rmse {rows[-1]['rmse']:.4f}, argmax dTE at k={rows[-1]['argmax_dte']}")

        # ---- fixed: one dedicated model per k ----
        te_fix, t_fix = [], 0.0
        for k in ks:
            t0 = time.time()
            te_fix.append(transfer_entropy(y, x, k=k, l=1, epochs=args.epochs))     # same (source, target) order as the amortised branch
            t_fix += time.time() - t0
            print(f"  seed {seed} fixed k={k}: te={te_fix[-1]:.4f}  (cum {t_fix:.0f}s)")
        te_fix = np.array(te_fix)
        rows.append(dict(seed=seed, approach="fixed", n_models=args.max_k,
                         train_s=t_fix, estimate_s=0.0, total_s=t_fix,
                         rmse=float(np.sqrt(np.mean((te_fix - gt) ** 2))),
                         argmax_dte=int(np.argmax(np.diff(te_fix, prepend=0.0))) + 1,
                         profile=";".join(f"{v:.4f}" for v in te_fix)))
        checkpoint()
        print(f"seed {seed} fixed ({args.max_k} models): total {t_fix:.0f}s, "
              f"rmse {rows[-1]['rmse']:.4f}, argmax dTE at k={rows[-1]['argmax_dte']}\n")

    print("=== summary (mean +/- std over seeds) ===")
    for approach in ("amortized", "fixed"):
        sel = [r for r in rows if r["approach"] == approach]
        tot = np.array([r["total_s"] for r in sel]); rmse = np.array([r["rmse"] for r in sel])
        print(f"{approach:9s}: total {tot.mean():7.0f}s +/- {tot.std():.0f}s   rmse {rmse.mean():.4f} +/- {rmse.std():.4f}   "
              f"lag detected at k=3 in {sum(r['argmax_dte'] == 3 for r in sel)}/{len(sel)} seeds")
    am = np.mean([r["total_s"] for r in rows if r["approach"] == "amortized"])
    fx = np.mean([r["total_s"] for r in rows if r["approach"] == "fixed"])
    print(f"speedup: {fx / am:.1f}x\nwrote {csv_path}")


if __name__ == "__main__":
    main()
