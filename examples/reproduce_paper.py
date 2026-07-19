"""Reproduce the TENDE synthetic benchmark (Section 5.1, Figures 1-4).

Tasks (paper defaults in parentheses):
  sample-size   TE vs T in {500, 1000, 5000, 10000}            (Figure 1)
  consistency   TE vs coupling strength lambda in [0, 1]       (Figure 2)
  redundant     TE vs number of redundant noise dimensions     (Figure 3)
  stacking      TE vs number of stacked independent replicates (Figure 4)

Each task runs the four TENDE variants on both systems (linear Gaussian,
Eq. 19; joint, Eq. 20) in both directions, averaged over seeds, and compares
against the exact ground truth. Results are written to CSV and, when
matplotlib is available, plotted in the paper's 2x2 layout.

The paper uses 5 seeds and T = 10000; a full task at those settings is many
GPU-hours, so everything is configurable:

    python examples/reproduce_paper.py sample-size --seeds 1
    python examples/reproduce_paper.py consistency --seeds 5 --variants TENDE-c
    python examples/reproduce_paper.py redundant --dims 0 4 10
    python examples/reproduce_paper.py stacking --quick
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np

from tende import (
    joint_ground_truth,
    joint_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
    stack_linear,
    stack_redundant,
    transfer_entropy,
)

VARIANTS = {
    "TENDE-c": dict(approach="conditional", estimator=1),
    "TENDEs-c": dict(approach="conditional", estimator=2),
    "TENDE-j": dict(approach="joint", estimator=1),
    "TENDEs-j": dict(approach="joint", estimator=2),
}

SYSTEMS = ("linear_gaussian", "joint")


def simulate(system: str, n: int, lam: float, seed: int):
    if system == "linear_gaussian":
        x, y = linear_gaussian_system(n, lam=lam, seed=seed)
        gt_xy, gt_yx = linear_gaussian_ground_truth(lam=lam)
    else:
        x, y = joint_system(n, lam=lam, seed=seed)
        gt_xy, gt_yx = joint_ground_truth(lam=lam)
    return x, y, gt_xy, gt_yx


def default_lambda(system: str, data: str = "native") -> float:
    # lambda is fixed when it is not the swept parameter (Section 5.1).
    if data == "agm":
        # te_datasim package defaults; these reproduce the paper's ground
        # truths (0.1276 / 0.4152). For the joint system lam is the threshold.
        from tende.agm_data import AGM_DEFAULT_LAM

        return AGM_DEFAULT_LAM[system]
    return 0.5


def build_configs(args) -> list[dict]:
    """One config per point on the task's x-axis, per system."""
    configs = []
    systems = getattr(args, "systems", list(SYSTEMS))
    if args.task == "sample-size":
        for system, n in itertools.product(systems, args.sizes):
            configs.append(dict(system=system, x_value=n, n=n))
    elif args.task == "consistency":
        for system, lam in itertools.product(systems, args.lambdas):
            configs.append(dict(system=system, x_value=lam, lam=lam))
    else:  # redundant / stacking
        for system, d in itertools.product(systems, args.dims):
            configs.append(dict(system=system, x_value=d, d=d))
    return configs


def make_dataset(args, cfg: dict, seed: int):
    """Return (x, y, gt_xy, gt_yx) arrays for one config and seed."""
    system = cfg["system"]
    n = cfg.get("n", args.samples)
    lam = cfg.get("lam", default_lambda(system, args.data))

    if args.data == "agm":
        # Use the AGM-TE benchmark simulators (te_datasim), i.e. the exact
        # data-generating code the TENDE paper used (Appendix C.1).
        from tende.agm_data import agm_simulate

        d = cfg.get("d", 0)
        redundant = d if args.task == "redundant" else 0
        replicates = d if args.task == "stacking" else 1
        return agm_simulate(
            system, n, seed, lam=lam, redundant=redundant, replicates=replicates
        )

    if args.task == "redundant":
        x, y, gt_xy, gt_yx = simulate(system, n, lam, seed)
        d = cfg["d"]
        if d > 0:
            # TE is invariant to the added white-noise dimensions (Eq. 21).
            x = stack_redundant(x, d, seed=10_000 + seed)
            y = stack_redundant(y, d, seed=20_000 + seed)
        return x, y, gt_xy, gt_yx

    if args.task == "stacking":
        d = cfg["d"]
        xs, ys, gt_xy, gt_yx = [], [], 0.0, 0.0
        for j in range(d):
            xj, yj, g_xy, g_yx = simulate(system, n, lam, seed * 1000 + j)
            xs.append(xj)
            ys.append(yj)
            gt_xy += g_xy  # TE is additive across replicates (Eq. 22).
            gt_yx += g_yx
        return stack_linear(xs), stack_linear(ys), gt_xy, gt_yx

    return simulate(system, n, lam, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["sample-size", "consistency", "redundant", "stacking"])
    parser.add_argument("--seeds", type=int, default=5, help="seeds to average (paper: 5)")
    parser.add_argument("--samples", type=int, default=10_000,
                        help="series length T when not the swept parameter (paper: 10000)")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 5000, 10_000],
                        help="sample-size task: values of T")
    parser.add_argument("--lambdas", type=float, nargs="+",
                        default=list(np.round(np.linspace(0.0, 1.0, 9), 3)),
                        help="consistency task: coupling strengths")
    parser.add_argument("--dims", type=int, nargs="+", default=None,
                        help="redundant/stacking tasks: dimension counts")
    parser.add_argument("--quick", action="store_true",
                        help="fast smoke settings (small T, few epochs, 1 seed)")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS),
                        choices=list(SYSTEMS), help="restrict to a subset of the systems")
    parser.add_argument("--data", choices=["native", "agm"], default="native",
                        help="data source: 'native' = this repo's simulators, "
                             "'agm' = the te_datasim simulators used by the paper")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.dims is None:
        args.dims = [0, 2, 4, 6, 8, 10] if args.task == "redundant" else [1, 2, 4, 6, 8, 10]
    if args.quick:
        args.seeds = 1
        args.samples = min(args.samples, 2000)
        args.epochs = 60
        args.sizes = [500, 1000, 2000]
        args.lambdas = [0.0, 0.5, 1.0]
        args.dims = args.dims[:3]

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"{args.task}.csv"
    rows: list[dict] = []
    configs = build_configs(args)
    total_fits = len(configs) * len(args.variants) * args.seeds * 2
    print(f"task={args.task}: {len(configs)} configs x {len(args.variants)} variants "
          f"x {args.seeds} seeds x 2 directions = {total_fits} fits\n")

    done = 0
    t_start = time.time()
    for cfg in configs:
        for variant in args.variants:
            for direction in ("xy", "yx"):
                estimates = []
                gt = None
                for seed in range(args.seeds):
                    x, y, gt_xy, gt_yx = make_dataset(args, cfg, seed)
                    src, tgt = (x, y) if direction == "xy" else (y, x)
                    gt = gt_xy if direction == "xy" else gt_yx
                    te = transfer_entropy(
                        src, tgt, k=1, l=1, epochs=args.epochs, seed=seed,
                        **VARIANTS[variant],
                    )
                    estimates.append(te)
                    done += 1
                mean, std = float(np.mean(estimates)), float(np.std(estimates))
                rows.append(dict(
                    task=args.task, data=args.data,
                    system=cfg["system"], x_value=cfg["x_value"],
                    variant=variant, direction=direction,
                    te_mean=mean, te_std=std, ground_truth=gt, n_seeds=args.seeds,
                ))
                elapsed = time.time() - t_start
                eta = elapsed / done * (total_fits - done)
                print(f"[{done:4d}/{total_fits}] {cfg['system']:15s} x={cfg['x_value']:<8} "
                      f"{variant:8s} TE({direction}) = {mean:7.4f} ± {std:.4f} "
                      f"(gt {gt:7.4f})  eta {eta / 60:.0f}m")
                # incremental checkpoint so partial runs are not lost
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)

    print(f"\nwrote {csv_path}")
    try:
        plot(rows, args)
    except ImportError:
        print("matplotlib not available; skipping figure")


def plot(rows: list[dict], args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xlabels = {
        "sample-size": "T",
        "consistency": "λ",
        "redundant": "Number of redundant dimensions",
        "stacking": "Number of concatenated dimensions",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex="col")
    titles = {"linear_gaussian": "Linear Gaussian system", "joint": "Joint system"}
    for col, system in enumerate(SYSTEMS):
        for row, direction in enumerate(("xy", "yx")):
            ax = axes[row][col]
            pts = [r for r in rows if r["system"] == system and r["direction"] == direction]
            if not pts:  # e.g. a --systems subset run
                continue
            xs = sorted({r["x_value"] for r in pts})
            ax.plot(xs, [next(r["ground_truth"] for r in pts if r["x_value"] == v) for v in xs],
                    "k--", label="Ground truth")
            for variant in args.variants:
                vp = sorted((r["x_value"], r["te_mean"], r["te_std"])
                            for r in pts if r["variant"] == variant)
                ax.errorbar([p[0] for p in vp], [p[1] for p in vp],
                            yerr=[p[2] for p in vp], marker="o", ms=3, capsize=2, label=variant)
            if row == 0:
                ax.set_title(titles[system])
            ax.set_ylabel(f"TE ({'X→Y' if direction == 'xy' else 'Y→X'})")
            if args.task == "sample-size":
                ax.set_xscale("log")
            if row == 1:
                ax.set_xlabel(xlabels[args.task])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(args.variants) + 1,
               frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig_path = args.out / f"{args.task}.png"
    fig.savefig(fig_path, dpi=150)
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
