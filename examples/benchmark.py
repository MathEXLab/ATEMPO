"""Reproduce a compact version of the paper's synthetic benchmark (Section 5).

Estimates transfer entropy in both directions on the linear Gaussian and
joint systems with all four TENDE variants and compares against the exact
ground truths.

Usage:
    python examples/benchmark.py            # T = 10000, paper-like settings
    python examples/benchmark.py --quick    # smaller/faster smoke run
"""

from __future__ import annotations

import argparse
import time

from tende import (
    joint_ground_truth,
    joint_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
    transfer_entropy,
)

VARIANTS = {
    "TENDE-c": dict(approach="conditional", estimator=1),
    "TENDEσ-c": dict(approach="conditional", estimator=2),
    "TENDE-j": dict(approach="joint", estimator=1),
    "TENDEσ-j": dict(approach="joint", estimator=2),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="smaller, faster run")
    parser.add_argument("--seeds", type=int, default=1, help="number of seeds to average")
    args = parser.parse_args()

    n = 4000 if args.quick else 10_000
    epochs = 100 if args.quick else 300

    systems = {
        "Linear Gaussian": (linear_gaussian_system, linear_gaussian_ground_truth()),
        "Joint": (joint_system, joint_ground_truth()),
    }

    for name, (simulate, (truth_xy, truth_yx)) in systems.items():
        print(f"\n=== {name} system (T={n}) ===")
        print(f"ground truth: TE(X->Y) = {truth_xy:.4f}   TE(Y->X) = {truth_yx:.4f}")
        for variant, cfg in VARIANTS.items():
            xy, yx = [], []
            t0 = time.time()
            for seed in range(args.seeds):
                x, y = simulate(n, seed=seed)
                kwargs = dict(**cfg, epochs=epochs, seed=seed)
                xy.append(transfer_entropy(x, y, k=1, l=1, **kwargs))
                yx.append(transfer_entropy(y, x, k=1, l=1, **kwargs))
            mean = lambda v: sum(v) / len(v)
            print(
                f"{variant:9s}  TE(X->Y) = {mean(xy):7.4f}   "
                f"TE(Y->X) = {mean(yx):7.4f}   [{time.time() - t0:.0f}s]"
            )


if __name__ == "__main__":
    main()
