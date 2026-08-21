"""Combine every forecasting run into one table and one figure.

The downstream experiment was run in several batches (the original four
systems, the multi-lag and weak-coupling systems, and the multi-source
system). This gathers all of them, keeping the most recent result for any
(system, n_train, seed) that appears more than once, and writes:

    <out>/forecasting_all.csv      every row, pooled
    <out>/forecasting_table.csv    mean improvement per system x n_train x arm
    <out>/forecasting_all.png      the figure

    python experiments/merge_forecasting.py --out results/forecasting_all
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende.viz import INK, INK_MUTED, PALETTE, SURFACE, style  # noqa: E402
from tende_datasets import REGISTRY  # noqa: E402

ARMS = ["naive_k1", "detected", "all_lags", "oracle", "oracle_source"]
LABEL = {"naive_k1": "naive (k=1)", "detected": "detected (ours)",
         "all_lags": "all lags 1–K", "oracle": "oracle (true lag)",
         "oracle_source": "oracle lag + source"}
COLOR = {"naive_k1": PALETTE[3], "detected": PALETTE[0], "all_lags": PALETTE[2],
         "oracle": PALETTE[1], "oracle_source": PALETTE[4]}


def load(paths):
    frames = []
    for p in paths:
        for f in sorted(glob.glob(str(p))):
            df = pd.read_csv(f)
            df["source_file"] = Path(f).parent.name
            df["mtime"] = Path(f).stat().st_mtime
            frames.append(df)
    if not frames:
        raise SystemExit("no forecasting CSVs found")
    df = pd.concat(frames, ignore_index=True)
    # a (system, n_train, seed, arm) may be re-run; keep the newest
    df = (df.sort_values("mtime")
            .drop_duplicates(["system", "n_train", "seed", "arm"], keep="last")
            .drop(columns=["mtime"]))
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+",
                   default=["results/forecasting*/forecasting.csv"])
    p.add_argument("--out", type=Path, default=Path("results/forecasting_all"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load(args.inputs)
    print(f"pooled {len(df)} rows | systems {sorted(df.system.unique())}")
    print(f"runs merged: {sorted(df.source_file.unique())}")
    df.to_csv(args.out / "forecasting_all.csv", index=False)

    tbl = (df[df.arm.isin(ARMS)]
           .pivot_table(index=["system", "n_train"], columns="arm",
                        values="improvement_pct"))
    tbl = tbl[[a for a in ARMS if a in tbl.columns]].round(1)
    det = (100 * df[df.arm == "detected"]
           .groupby(["system", "n_train"]).detection_correct.mean()).round(0)
    tbl["detect %"] = det
    base = (df[df.arm == "own_past"]
            .groupby(["system", "n_train"]).mse.mean()).round(3)
    tbl.insert(0, "baseline MSE", base)
    tbl.to_csv(args.out / "forecasting_table.csv")
    print("\n=== MSE improvement over own-past-only (%), higher is better ===")
    print(tbl.to_string())

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = [s for s in REGISTRY if s in set(df.system)]
    ncol = min(4, len(systems))
    nrow = int(np.ceil(len(systems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.5 * nrow),
                             facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, sysname in zip(axes, systems):
        sub = df[df.system == sysname]
        sizes = sorted(sub.n_train.unique())
        present = [a for a in ARMS if a in set(sub.arm)]
        x, w = np.arange(len(sizes)), 0.8 / len(present)
        for j, arm in enumerate(present):
            g = sub[sub.arm == arm].groupby("n_train").improvement_pct
            mu = [g.mean().get(n, np.nan) for n in sizes]
            sd = [g.std().get(n, 0.0) for n in sizes]
            ax.bar(x + (j - (len(present) - 1) / 2) * w, mu, w * 0.9,
                   yerr=sd, capsize=2, error_kw=dict(elinewidth=0.8, ecolor=INK),
                   color=COLOR[arm], label=LABEL[arm], zorder=3)
        ax.axhline(0, color=INK_MUTED, lw=1)
        acc = sub[sub.arm == "detected"].groupby("n_train").detection_correct.mean()
        for xi, n in zip(x, sizes):
            if n in acc:
                ax.annotate(f"{100*acc[n]:.0f}%", (xi, ax.get_ylim()[1]),
                            xytext=(0, -11), textcoords="offset points",
                            ha="center", fontsize=7.5, color=PALETTE[0])
        ax.set_xticks(x, [f"n={n}" for n in sizes], fontsize=8)
        lags = REGISTRY[sysname].true_lags
        ax.set_title(f"{sysname}\ntrue lags {lags}", color=INK, fontsize=9.5)
        style(ax)
    for ax in axes[len(systems):]:
        ax.set_visible(False)
    axes[0].set_ylabel("MSE improvement over own-past-only (%)\nhigher is better",
                       color=INK, fontsize=9)
    handles, labels = [], []
    for ax in axes[:len(systems)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK,
               loc="lower center", ncol=len(labels))
    fig.suptitle("Downstream forecasting: using the discovered lag "
                 "(blue % = how often the lag set was recovered exactly)",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    path = args.out / "forecasting_all.png"
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()