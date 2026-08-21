"""Schematic opening figure: one diffusion model -> the whole TE(k, l) matrix.

Reads left to right:

  A  the data — two coupled series, delay unknown
  B  what the model does — one denoiser trained on every lag window, drawn on
     the data itself rather than as an abstract grid
  C  the answer — the estimated matrix, with the marginal gain dTE(k) beside
     it so the recovered delay is read off directly

Panel C uses a REAL estimate from the benchmark, not the ground truth.

    python experiments/plot_intro_figure.py --system lag_nonlin_m3
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende.metrics import marginal_gains  # noqa: E402
from tende.viz import (  # noqa: E402
    GRID,
    INK,
    INK_MUTED,
    PALETTE,
    SURFACE,
    matrix_panel,
    style,
)
from tende_datasets import REGISTRY, get_system  # noqa: E402

C_SRC, C_TGT, C_HL = PALETTE[0], PALETTE[5], PALETTE[1]


def load_estimate(bench, system, method="tende-amortized", seed=0):
    for f in sorted(glob.glob(f"{bench}/*/matrices.json")):
        for r in json.load(open(f)):
            if (r["system"] == system and r["method"] == method
                    and int(r["seed"]) == seed):
                return np.array(r["M_xy"], float), r
    return None, None


def series(system, n, seed, win):
    src, tgt, _, lags = get_system(system, n, seed)
    s = np.asarray(src); t = np.asarray(tgt)
    s = s[:, None] if s.ndim == 1 else s
    t = t[:, None] if t.ndim == 1 else t
    s0, t0 = s[:, 0], t[:, 0]
    pad = 16
    i = int(np.argmax(np.abs(s0[pad:len(s0) - win]))) + pad
    lo, hi = max(0, i - pad), min(len(s0), i - pad + win)
    return s0, t0, i, lo, hi, (lags[0] if lags else 1)


def panel_data(ax, s0, t0, i, lo, hi, m):
    x = np.arange(lo, hi)
    ax.plot(x, s0[lo:hi], lw=1.4, color=C_SRC, label="source")
    ax.plot(x, t0[lo:hi], lw=2.0, color=C_TGT, label="target", zorder=4)
    top = max(t0[lo:hi].max(), s0[lo:hi].max())
    rng = top - min(t0[lo:hi].min(), s0[lo:hi].min())
    ax.annotate("", xy=(i + m, top + 0.10 * rng), xytext=(i, top + 0.10 * rng),
                arrowprops=dict(arrowstyle="<->", color=INK_MUTED, lw=1.5))
    ax.annotate("delay?", (i + m / 2, top + 0.10 * rng), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=10, color=INK_MUTED)
    ax.axvline(i, color=C_SRC, lw=1.2, alpha=0.6)
    ax.axvline(i + m, color=C_TGT, lw=1.2, alpha=0.6)
    ax.set_ylim(top=top + 0.30 * rng)
    ax.set_xlim(lo, hi)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left", ncol=2)
    ax.set_xlabel("time", color=INK, fontsize=9)
    style(ax)


def panel_windows(ax, s0, t0, i, K, shown=(1, 3, 6)):
    """One denoiser, every lag window — shown on the data, no grid."""
    lo, hi = i - K - 2, i + 4
    x = np.arange(lo, hi)
    ax.plot(x, s0[lo:hi], "-o", ms=4, lw=1.4, color=C_SRC, mec=SURFACE, mew=0.8)
    ax.plot(x, t0[lo:hi], "-o", ms=4, lw=1.4, color=C_TGT, mec=SURFACE, mew=0.8,
            alpha=0.35)
    ax.plot([i], [t0[i]], "o", ms=11, color=C_TGT, mec=SURFACE, mew=1.6, zorder=6)
    ax.annotate("predict this\n(denoise it)", (i, t0[i]), xytext=(10, 12),
                textcoords="offset points", fontsize=8.5, color=C_TGT)

    base = min(s0[lo:hi].min(), t0[lo:hi].min())
    rng = max(s0[lo:hi].max(), t0[lo:hi].max()) - base
    for j, k in enumerate(shown):
        y = base - (0.22 + 0.20 * j) * rng
        ax.annotate("", xy=(i - k - 0.35, y), xytext=(i - 0.65, y),
                    arrowprops=dict(arrowstyle="|-|,widthA=0.4,widthB=0.4",
                                    color=C_HL, lw=1.6))
        ax.text(i - k / 2 - 0.5, y - 0.06 * rng, f"k = {k}", ha="center", va="top",
                fontsize=8.5, color=C_HL)
    ax.text(i - K / 2, base - (0.22 + 0.20 * len(shown)) * rng,
            "…every lag window, one shared network",
            ha="center", va="top", fontsize=9, color=INK)
    ax.set_ylim(base - (0.30 + 0.20 * len(shown)) * rng, None)
    ax.set_xlim(lo - 0.5, hi - 0.5)
    ax.set_xlabel("time", color=INK, fontsize=9)
    style(ax, grid_axis=None)


def panel_answer_side(ax_mat, ax_bar, fig, M, K):
    """k on the y-axis (as everywhere else in the project); the marginal gain
    sits to the RIGHT of the matrix, sharing that axis."""
    dte = marginal_gains(M).mean(axis=1)
    k_hat = int(np.argmax(dte)) + 1
    ks = np.arange(1, K + 1)

    matrix_panel(ax_mat, M, "", vmin=0, vmax=float(M.max()), fig=None)
    ax_mat.axhline(k_hat - 1.5, color=C_HL, lw=2.2, ls="--", zorder=6)

    ax_bar.barh(ks - 1, dte, color=[C_HL if k == k_hat else GRID for k in ks],
                height=0.72, zorder=3)
    ax_bar.set_ylim(-0.5, K - 0.5)
    ax_bar.set_yticks([])
    ax_bar.axhline(k_hat - 1.5, color=C_HL, lw=2.2, ls="--", zorder=6)
    ax_bar.set_xlabel("new information\nadded by lag k", color=INK, fontsize=8.5)
    ax_bar.annotate(f"delay = {k_hat}", xy=(dte[k_hat - 1], k_hat - 1),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=14, color=C_HL, fontweight="bold")
    style(ax_bar, grid_axis="x")
    return k_hat


def panel_answer_below(ax_mat, ax_bar, fig, M, K):
    """k on the x-axis: the matrix is transposed so the marginal gain reads as
    a conventional profile underneath it."""
    dte = marginal_gains(M).mean(axis=1)
    k_hat = int(np.argmax(dte)) + 1
    ks = np.arange(1, K + 1)
    Mt = M.T                                   # rows = l, cols = k

    im = ax_mat.imshow(Mt, origin="lower", aspect="auto", vmin=0,
                       vmax=float(M.max()), cmap=_seq())
    for l in range(Mt.shape[0]):
        for k in range(Mt.shape[1]):
            frac = Mt[l, k] / (M.max() + 1e-12)
            ax_mat.text(k, l, f"{Mt[l, k]:.2f}", ha="center", va="center",
                        fontsize=7.5, color=SURFACE if frac > 0.55 else INK)
    ax_mat.set_xticks(range(K), [str(k) for k in ks])
    ax_mat.set_yticks(range(Mt.shape[0]), [str(i + 1) for i in range(Mt.shape[0])])
    ax_mat.set_ylabel("l (conditioning lags)", color=INK, fontsize=8.5)
    ax_mat.axvline(k_hat - 1.5, color=C_HL, lw=2.2, ls="--", zorder=6)
    ax_mat.tick_params(labelbottom=False)
    style(ax_mat, grid_axis=None)
    fig.colorbar(im, ax=ax_mat, shrink=0.9).outline.set_visible(False)

    ax_bar.bar(ks - 1, dte, color=[C_HL if k == k_hat else GRID for k in ks],
               width=0.72, zorder=3)
    ax_bar.set_xlim(-0.5, K - 0.5)
    ax_bar.set_xticks(range(K), [str(k) for k in ks])
    ax_bar.axvline(k_hat - 1.5, color=C_HL, lw=2.2, ls="--", zorder=6)
    ax_bar.set_xlabel("k (source lags)", color=INK, fontsize=9)
    ax_bar.set_ylabel("new info\nfrom lag k", color=INK, fontsize=8.5)
    ax_bar.annotate(f"delay = {k_hat}", xy=(k_hat - 1, dte[k_hat - 1]),
                    xytext=(6, 6), textcoords="offset points",
                    fontsize=14, color=C_HL, fontweight="bold")
    style(ax_bar)
    return k_hat


def _seq():
    from matplotlib.colors import LinearSegmentedColormap
    from tende.viz import SEQUENTIAL
    return LinearSegmentedColormap.from_list("seq", SEQUENTIAL)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", default="lag_nonlin_m3")
    p.add_argument("--bench", type=Path, default=Path("results/bench"))
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout", choices=["side", "below"], default="side")
    p.add_argument("--out", type=Path, default=Path("results/intro_figure.png"))
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M, rec = load_estimate(args.bench, args.system, seed=args.seed)
    if M is None:
        raise SystemExit(f"no estimated matrix for {args.system} under {args.bench}")
    K, L = M.shape

    if args.layout == "side":
        fig = plt.figure(figsize=(15.5, 4.8), facecolor=SURFACE)
        gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1.2, 1.05, 0.75], wspace=0.32)
        axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axMat, axBar = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])
    else:
        fig = plt.figure(figsize=(15.5, 4.8), facecolor=SURFACE)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.2, 1.5],
                              height_ratios=[1.35, 1.0], wspace=0.32, hspace=0.12)
        axA, axB = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
        axMat, axBar = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])

    s0, t0, i, lo, hi, m = series(args.system, args.samples, args.seed, win=60)
    panel_data(axA, s0, t0, i, lo, hi, m)
    panel_windows(axB, s0, t0, i, K)
    k_hat = (panel_answer_side if args.layout == "side" else panel_answer_below)(
        axMat, axBar, fig, M, K)

    heads = [("Multivariate time series", "delay unknown", 0.175),
             ("One diffusion model", "trained across every lag", 0.455),
             ("TE at every lag", "delay identified", 0.80)]
    for title, sub, x in heads:
        fig.text(x, 0.955, title, ha="center", fontsize=13, color=INK,
                 fontweight="bold")
        fig.text(x, 0.895, sub, ha="center", fontsize=10.5, color=INK_MUTED)
    for x0, x1 in ((0.312, 0.345), (0.598, 0.632)):
        fig.add_artist(plt.matplotlib.patches.FancyArrowPatch(
            (x0, 0.925), (x1, 0.925), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=22, color=INK, lw=2.0))

    fig.tight_layout(rect=(0.01, 0.02, 0.99, 0.86))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    print(f"wrote {args.out}")
    print(f"  {args.system}: true lag {REGISTRY[args.system].true_lags}, "
          f"recovered k = {k_hat} (from a real {rec['method']} estimate, seed {args.seed})")


if __name__ == "__main__":
    main()