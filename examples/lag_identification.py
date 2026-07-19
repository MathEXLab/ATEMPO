"""Causal-lag identification with the variable-lag (amortized) TENDE model.

For each known-lag dataset (tende.lagged_data — our own generator, separate
from te_datasim), a single amortized model is trained at max_k lags; the
TE(k) profile is then read off with forward passes only. Planted lags are
detected from the marginal information gains

    dTE(k) = TE(k) - TE(k-1),   detected = {k : dTE(k) > tau * max_k dTE(k)}

Ground-truth TE(k) is exact for every k (linear Gaussian system), so both the
profile and the recovered lags can be scored.

Usage:
    python examples/lag_identification.py            # 3 scenarios, ~20 min on GPU
    python examples/lag_identification.py --quick    # smoke settings
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from tende import (
    lagged_linear_gaussian_ground_truth,
    lagged_linear_gaussian_system,
    transfer_entropy_profile,
)

SCENARIOS = {
    # name: (couplings, b_y, max_k)  — b_y = 0 gives a step TE(k) profile,
    # b_y = 0.4 (AGM default) a gradual rise saturating at the true lag.
    "step_m3": ({3: 0.5}, 0.0, 6),
    "gradual_m3": ({3: 0.5}, 0.4, 6),
    "two_lags_m2_m4": ({2: 0.4, 4: 0.4}, 0.4, 6),
    # edge cases: heavy information leakage smears the profile before the
    # true lag; a lag beyond max_k should yield NO detection, not a spurious one
    "smeared_m3_by09": ({3: 0.5}, 0.9, 6),
    "beyond_max_k_m8": ({8: 0.5}, 0.4, 5),
}


def detect_lags(dte: np.ndarray, tau: float = 0.25, floor: float = 0.01) -> list[int]:
    """Lags whose marginal gain exceeds tau * (largest marginal gain) AND an
    absolute floor (in nats). The floor makes 'no detectable lag in range' a
    possible answer when the whole profile is flat."""
    return [k + 1 for k, v in enumerate(dte) if v > max(tau * dte.max(), floor)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--tau", type=float, default=0.25)
    parser.add_argument("--floor", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS),
                        choices=list(SCENARIOS))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/lag_id"))
    args = parser.parse_args()
    if args.quick:
        args.samples, args.epochs = 2000, 60

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.scenarios:
        couplings, by, max_k = SCENARIOS[name]
        t0 = time.time()
        x, y = lagged_linear_gaussian_system(
            args.samples, couplings=couplings, by=by, seed=args.seed
        )
        # direction Y -> X (y drives x); one amortized fit, whole TE(k) profile
        te = transfer_entropy_profile(
            y, x, max_k=max_k, max_l=1,
            epochs=args.epochs, seed=args.seed,
        )[:, 0]
        gt = np.array([
            lagged_linear_gaussian_ground_truth(k, 1, couplings=couplings, by=by)[1]
            for k in range(1, max_k + 1)
        ])
        dte = np.diff(te, prepend=0.0)
        detected = detect_lags(dte, args.tau, args.floor)
        true_lags = sorted(couplings)
        # lags beyond max_k cannot be found; correct behavior is no detection
        expected = [m for m in true_lags if m <= max_k]
        print(f"\n{name}  (true lags {true_lags}, b_y={by}, max_k={max_k})  [{time.time()-t0:.0f}s]")
        print(f"  k:      {list(range(1, max_k + 1))}")
        print(f"  TE est: {np.round(te, 4).tolist()}")
        print(f"  TE gt:  {np.round(gt, 4).tolist()}")
        print(f"  dTE:    {np.round(dte, 4).tolist()}")
        verdict = "CORRECT" if detected == expected else "WRONG"
        print(f"  detected lags: {detected}  (expected in range: {expected})  ->  {verdict}")
        for k in range(1, max_k + 1):
            rows.append(dict(
                scenario=name, true_lags=str(true_lags), b_y=by, k=k,
                te_est=te[k - 1], te_gt=gt[k - 1], dte=dte[k - 1],
                detected=k in detected,
            ))

    csv_path = args.out / "lag_identification.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {csv_path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(args.scenarios)
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, name in zip(axes, args.scenarios):
            pts = [r for r in rows if r["scenario"] == name]
            ks = [r["k"] for r in pts]
            ax.step(ks, [r["te_gt"] for r in pts], where="post", ls="--", c="k", label="ground truth")
            ax.plot(ks, [r["te_est"] for r in pts], "o-", label="TENDE (amortized)")
            for r in pts:
                if r["detected"]:
                    ax.axvline(r["k"], color="tab:red", alpha=0.3)
            ax.set_title(name)
            ax.set_xlabel("k (source lags)")
        axes[0].set_ylabel("TE(k, l=1) [nats]")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(args.out / "lag_identification.png", dpi=150)
        print(f"wrote {args.out / 'lag_identification.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
