"""Plotting primitives for TE matrices and benchmark results.

Kept in the module rather than the notebook so figures are reproducible and
the notebook stays readable. Colours come from a validated categorical
palette (CVD-safe: worst adjacent pair dE 24.7; contrast >= 3:1 on the light
surface), used in a fixed order and never cycled.

    from atempo.viz import matrix_panel, dumbbell, PALETTE
"""

from __future__ import annotations

import numpy as np

# categorical slots, fixed order
PALETTE = [ "#e87ba4",'#2ca02c','#d62728','#8c564b','#9467bd','#ff7f0e', '#1f77b4',]
SEQUENTIAL = ["#fcfcfb", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
              "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
              "#104281", "#0d366b"]
DIVERGING = ["#256abf", "#f0efec", "#e34948"]
INK, INK_MUTED, INK_LIGHT = "#262625", "#6f6e6a", "#fcfcfb"
SURFACE, GRID = "#fcfcfb", "#e8e7e4"

TEMPO_BLUE = PALETTE[6]                        # "#1f77b4"
METHOD_COLOR = {
    "ATEMPO":   TEMPO_BLUE,
    "ATEMPO lag only":  TEMPO_BLUE,
    "ATEMPO lag only (per-window)":  TEMPO_BLUE,
    "TENDE":      PALETTE[5],
    "npeet":            PALETTE[3],
    "mine":             PALETTE[4],
    "ccmi":             PALETTE[0],
    "njee":             PALETTE[1],
    # added for the WEATHER-5K selector comparison
    "pcmi":             PALETTE[5],   # "#ff7f0e"
    "liang":            PALETTE[1],   # "#2ca02c"
    "atempo":           TEMPO_BLUE,   # the amortized estimator, same blue as tende
}

# NOTE ON COLOUR-BLIND SAFETY. Several pairs in PALETTE are not separable under
# protanopia -- worst of all tende/atempo "#1f77b4" against mine "#9467bd", which
# differ by dE 1.7 (protan) and only 14.2 in normal vision, below the dE 15 floor.
# Any figure showing both MUST carry identity on a second channel (marker shape
# and direct labels), never on colour alone. Measured with the dataviz skill's
# validate_palette.js on the all-pairs list.
METHOD_LABEL = {
    "ATEMPO lag only": "TENDE amortized (ours)", "TENDE": "TENDE fixed-lag",
    "npeet": "NPEET (kNN)",
}


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, colors)


def style(ax, grid_axis="y"):
    """Recessive chrome: no spines, no ticks, faint grid."""
    ax.tick_params(colors=INK, length=0, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.6, zorder=0)
    return ax


def matrix_panel(ax, M, title="", vmin=None, vmax=None, diverging=False,
                 fig=None, annotate=True):
    """One TE(k, l) heatmap with per-cell values. Sequential for magnitude,
    diverging (centred at 0) for signed error."""
    from matplotlib.colors import TwoSlopeNorm

    if diverging:
        lim = max(float(np.nanmax(np.abs(M))), 1e-9)
        kw = dict(norm=TwoSlopeNorm(0.0, -lim, lim), cmap=_cmap(DIVERGING, "div"))
        lo, hi = -lim, lim
    else:
        lo = 0.0 if vmin is None else vmin
        hi = float(np.nanmax(M)) if vmax is None else vmax
        kw = dict(vmin=lo, vmax=hi, cmap=_cmap(SEQUENTIAL, "seq"))
    im = ax.imshow(M, origin="lower", aspect="auto", **kw)
    if annotate:
        for k in range(M.shape[0]):
            for l in range(M.shape[1]):
                frac = (M[k, l] - lo) / (hi - lo + 1e-12)
                ax.text(l, k, f"{M[k, l]:.3f}", ha="center", va="center", fontsize=7.5,
                        color=INK_LIGHT if 0.55 < frac <= 1 else INK)
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_xlabel("l (conditioning lags)", color=INK, fontsize=8.5)
    ax.set_ylabel("k (source lags)", color=INK, fontsize=8.5)
    ax.set_xticks(range(M.shape[1]), [str(i + 1) for i in range(M.shape[1])])
    ax.set_yticks(range(M.shape[0]), [str(i + 1) for i in range(M.shape[0])])
    style(ax, grid_axis=None)
    if fig is not None:
        fig.colorbar(im, ax=ax, shrink=0.85).outline.set_visible(False)
    return im


def dumbbell(ax, labels, left, right, left_err=None, right_err=None,
             left_name="", right_name="", left_color=None, right_color=None,
             log=True, annotate_ratio=True):
    """Paired comparison, one row per label — the clearest form for 'which
    method wins where'."""
    import matplotlib.pyplot as plt

    lc = left_color or PALETTE[0]
    rc = right_color or PALETTE[5]
    left, right = np.asarray(left, float), np.asarray(right, float)
    for i, (a, b) in enumerate(zip(left, right)):
        ax.plot([a, b], [i, i], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        ax.errorbar(a, i, xerr=None if left_err is None else left_err[i], color=lc,
                    marker="o", ms=8, mec=SURFACE, mew=1.2, capsize=2,
                    elinewidth=1, zorder=3)
        ax.errorbar(b, i, xerr=None if right_err is None else right_err[i], color=rc,
                    marker="o", ms=8, mec=SURFACE, mew=1.2, capsize=2,
                    elinewidth=1, zorder=3)
        if annotate_ratio and min(a, b) > 0:
            better = left_name if a < b else right_name
            ax.annotate(f"{max(a,b)/min(a,b):.1f}x {better}", (max(a, b), i),
                        xytext=(16, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=lc if a < b else rc)
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(right=ax.get_xlim()[1] * 4)
    style(ax, grid_axis="x")
    if left_name or right_name:
        ax.legend(handles=[
            plt.Line2D([], [], marker="o", ls="", ms=8, color=lc, mec=SURFACE,
                       label=left_name),
            plt.Line2D([], [], marker="o", ls="", ms=8, color=rc, mec=SURFACE,
                       label=right_name)],
            frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")
    return ax


def profile_plot(ax, ks, curves, truth=None, true_lags=(), ylabel="TE(k)"):
    """TE(k) profiles for several methods, with the analytic curve and the
    planted lags marked."""
    if truth is not None:
        ax.step(ks, truth, where="mid", color=INK, ls="--", lw=1.5,
                label="ground truth", zorder=4)
    for name, y in curves.items():
        ax.plot(ks, y, "o-", ms=4, lw=1.8, color=METHOD_COLOR.get(name, PALETTE[0]),
                mec=SURFACE, mew=0.8, label=METHOD_LABEL.get(name, name), zorder=3)
    for m in true_lags:
        ax.axvline(m, color=INK_MUTED, ls=":", lw=1, zorder=2)
    ax.set_xticks(ks)
    ax.set_xlabel("k (source lags included)", color=INK, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK, fontsize=8.5)
    style(ax)
    return ax
