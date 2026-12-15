"""Builds docs/assets/surface_to_profile.gif for the project page.

Three steps, left to right: the TE(k, l, t) surface -> one row of it at fixed l and t -> the delay
profile. The first two panels are the schematic of notebooks/paper_results.ipynb (F_te_tensor_schematic
and F_te_tensor_schematic_bars: illustration only, no data), made cumulative in k. The third is real: ATEMPO's dTE(k, t) for
TMP -> DEW on WEATHER-5K, the surface of Figure 2(a), read from results/weather5k/te_h256.

    uv run python docs/make_explainer_gif.py
"""
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from atempo.viz import GRID, INK, INK_MUTED, SEQUENTIAL  # noqa: E402

SEQ_CMAP = LinearSegmentedColormap.from_list("seq", SEQUENTIAL[1:])
BG, RED, BAR_C, BAR_HOT = "white", "#c8322b", "#cdd7e8", "#2a78d6"
plt.rcParams["mathtext.fontset"] = "stix"

# ---- schematic tensor (same construction as the notebook) ----
KS, LS, SCHEM_L = 10, 10, 5
TS = np.array([0.12, 0.36, 0.6, 0.84])
KC, LC = np.array([3.0, 4.5, 6.5, 8.0]), np.array([4.0, 4.5, 5.5, 6.0])
KK, LL = np.meshgrid(np.arange(1, KS + 1), np.arange(1, LS + 1), indexing="ij")
# Per-lag gains: a bump in k around the delay. TE(k, l, t) is their running sum over k, so it rises to a
# plateau once k passes the delay (Eq. 2 of the paper: TE never decreases in k).
GAINS = [np.exp(-((KK - a) ** 2) / (2 * 1.1 ** 2) - ((LL - b) ** 2) / (2 * 2.2 ** 2)) for a, b in zip(KC, LC)]
MATS = [np.cumsum(G, axis=0) for G in GAINS]
MATS = [M / max(m.max() for m in MATS) for M in MATS]
ROW = MATS[0][:, SCHEM_L - 1]                                     # TE(k, l = 5, t_1)

# ---- real WEATHER-5K delay profile over the year ----
KH, PAIR = 72, ("TMP", "DEW")
z = np.load(f"{ROOT}/results/weather5k/te_h256/fine_time_{PAIR[0]}_to_{PAIR[1]}_b12.npz", allow_pickle=True)
D, TT = z["fine_k"][:, :KH].clip(0), z["fine_t"]
ZMAX = np.percentile(D[:, 1:], 99.5) * 1.05


def panes(ax):
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor(BG); pane.set_edgecolor(GRID)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo["grid"]["color"] = GRID; a._axinfo["grid"]["linewidth"] = 0.5


def render(red_row=False, mid=False, grow=1.0, diff=False, right=False, red_slice=False):
    """One full frame as an RGB image. Each flag switches one element on."""
    fig = plt.figure(figsize=(15, 6.0), dpi=100, facecolor=BG)

    # --- 1: the surface ---
    ax = fig.add_axes([-0.02, 0.17, 0.37, 0.72], projection="3d", facecolor=BG, computed_zorder=False)
    KE, LE = np.meshgrid(np.arange(0.5, KS + 1), np.arange(0.5, LS + 1), indexing="ij")
    norm = Normalize(0, 1)
    for i, (t, M) in enumerate(zip(TS[::-1], MATS[::-1])):        # back to front
        ax.plot_surface(KE, np.full_like(KE, t), LE, facecolors=SEQ_CMAP(norm(M)), rstride=1, cstride=1,
                        linewidth=0.3, edgecolor=(1, 1, 1, 0.6), shade=False, zorder=i)
    if red_row:                                                    # the row l = 5 of the t_1 matrix
        lo, hi, y = SCHEM_L - 0.5, SCHEM_L + 0.5, TS[0] - 0.004
        ax.add_collection3d(Poly3DCollection([[(0.5, y, lo), (KS + 0.5, y, lo), (KS + 0.5, y, hi), (0.5, y, hi)]],
                                             facecolor=(0.78, 0.2, 0.17, 0.22), edgecolor=RED, linewidth=2.2, zorder=10))
    ax.set_xlim(0.5, KS + 0.5); ax.set_ylim(0, 1); ax.set_zlim(0.5, LS + 0.5)
    ax.set_xticks([1, 5, 10]); ax.set_zticks([1, 5, 10]); ax.set_yticks(TS)
    ax.set_yticklabels([f"$t_{i + 1}$" for i in range(4)])
    ax.set_xlabel("source lag k", color=INK, fontsize=11, labelpad=4)
    ax.set_ylabel("position in record t", color=INK, fontsize=11, labelpad=10)
    ax.set_zlabel("conditioning depth l", color=INK, fontsize=11, labelpad=2)
    ax.tick_params(labelsize=9.5, colors=INK, pad=1); panes(ax)
    ax.view_init(elev=20, azim=-48); ax.set_box_aspect((1.5, 2.4, 1.2), zoom=0.92)
    fig.text(0.165, 0.94, "1   One fit returns the whole surface", ha="center", color=INK, fontsize=14, weight="bold")
    fig.text(0.165, 0.895, "schematic", ha="center", color=INK_MUTED, fontsize=10.5, style="italic")
    fig.text(0.165, 0.06, r"$\mathrm{TE}^{X\to Y}(k,\,l,\,t)$", ha="center", color=INK, fontsize=21)

    # --- 2: one row of it ---
    if mid:
        fig.text(0.50, 0.94, "2   Read one row: fix l and t", ha="center", color=INK, fontsize=14, weight="bold")
        fig.text(0.50, 0.895, "schematic", ha="center", color=INK_MUTED, fontsize=10.5, style="italic")
        fig.text(0.50, 0.06, r"$\mathrm{TE}^{X\to Y}(k,\,l=5,\,t=t_1)$", ha="center", color=INK, fontsize=21)
        fig.patches.append(matplotlib.patches.FancyArrowPatch((0.275, 0.075), (0.375, 0.075), transform=fig.transFigure,
                           arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.3))
        bx = fig.add_axes([0.405, 0.30, 0.19, 0.48], facecolor=BG)
        ks = np.arange(1, KS + 1)
        colors = [BAR_HOT if (diff and k in (2, 3)) else BAR_C for k in ks]
        bx.bar(ks, ROW * grow, width=0.7, color=colors, lw=0)
        for s in ("top", "right"): bx.spines[s].set_visible(False)
        for s in ("left", "bottom"): bx.spines[s].set_color(INK); bx.spines[s].set_linewidth(0.9)
        bx.tick_params(colors=INK, labelsize=11, length=3.5, width=0.9)
        bx.set_xticks([1, 5, 10]); bx.set_ylim(0, 1.05); bx.set_yticks([0, 0.5, 1]); bx.set_xlim(0.2, 10.8)
        bx.set_xlabel("source lag $k$", color=INK, fontsize=12.5); bx.set_ylabel("TE(k, l = 5, t)", color=INK, fontsize=12.5)
        bx.set_title("$t_1$", color=INK, fontsize=13)
        if diff:                                                   # the difference between neighbouring bars
            bx.plot([1.5, 1.65], [ROW[1], ROW[1]], color=RED, ls=":", lw=1.4)
            bx.plot([1.5, 2.65], [ROW[2], ROW[2]], color=RED, ls=":", lw=1.4)
            bx.annotate("", xy=(1.5, ROW[2]), xytext=(1.5, ROW[1]), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.5, shrinkA=0, shrinkB=0))
            bx.text(0.35, ROW[2] + 0.05, "TE(3) \u2212 TE(2)", color=RED, fontsize=12.5, va="bottom", weight="bold")

    # --- 3: the delay profile, real data ---
    if right:
        fig.text(0.825, 0.94, "3   Difference along k: the delay profile", ha="center", color=INK, fontsize=14, weight="bold")
        fig.text(0.825, 0.895, "WEATHER-5K, temperature → dew point, one fit", ha="center", color=INK_MUTED, fontsize=10.5, style="italic")
        fig.text(0.825, 0.06, r"$\delta_k(l,\,t)\ :=\ \mathrm{TE}^{X\to Y}(k,l,t)-\mathrm{TE}^{X\to Y}(k-1,l,t)$", ha="center", color=INK, fontsize=17)
        fig.patches.append(matplotlib.patches.FancyArrowPatch((0.60, 0.075), (0.655, 0.075), transform=fig.transFigure,
                           arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.3))
        cx = fig.add_axes([0.605, 0.15, 0.37, 0.74], projection="3d", facecolor=BG, computed_zorder=False)
        ks = np.arange(1, KH + 1); K2, T2 = np.meshgrid(ks, TT)
        cx.plot_surface(K2, T2, np.minimum(D, ZMAX), cmap=SEQ_CMAP, vmin=0, vmax=ZMAX / 1.05, rstride=1, cstride=1,
                        linewidth=0.25, edgecolor=(1, 1, 1, 0.5), shade=False, zorder=1)
        Yw, Zw = np.meshgrid(TT, np.linspace(0, ZMAX, 2))          # lag 1 (persistence) runs off the top of the box
        cx.plot_surface(np.ones_like(Yw), Yw, Zw, color=SEQUENTIAL[-1], alpha=0.95, linewidth=0, shade=False, zorder=2)
        if red_slice:                                              # the profile at the first position in the year
            cx.plot(ks, np.full(KH, TT[0]), np.minimum(D[0], ZMAX), color=RED, lw=2.2, zorder=5)
        cx.set_xlim(1, KH); cx.set_ylim(TT[0], TT[-1]); cx.set_zlim(0, ZMAX)
        cx.set_xticks([1, 12, 24, 36, 48, 60, 72]); cx.set_yticks([0, 0.25, 0.5, 0.75]); cx.set_yticklabels(["Jan", "Apr", "Jul", "Oct"])
        cx.set_zticks(np.round(np.linspace(0, ZMAX / 1.05, 3), 2))
        cx.set_xlabel("source lag k (hours)", color=INK, fontsize=11, labelpad=6)
        cx.set_ylabel("position in the year t", color=INK, fontsize=11, labelpad=6)
        cx.set_zlabel("δTE(k, t)  [nats]", color=INK, fontsize=11, labelpad=4)
        cx.tick_params(labelsize=9.5, colors=INK, pad=1); panes(cx)
        cx.view_init(elev=30, azim=-75); cx.set_box_aspect((2.3, 1.4, 1.0), zoom=0.86)

    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor=BG); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("RGB")


# (state, hold in ms, crossfade frames into the next state)
STATES = [
    (dict(), 1100, 5),
    (dict(red_row=True), 1300, 5),
    (dict(red_row=True, mid=True, grow=0.0), 60, 0),
    (dict(red_row=True, mid=True, grow=0.3), 60, 0),
    (dict(red_row=True, mid=True, grow=0.6), 60, 0),
    (dict(red_row=True, mid=True, grow=0.85), 60, 0),
    (dict(red_row=True, mid=True, grow=1.0), 1200, 5),
    (dict(red_row=True, mid=True, diff=True), 1700, 6),
    (dict(red_row=True, mid=True, diff=True, right=True), 1300, 5),
    (dict(red_row=True, mid=True, diff=True, right=True, red_slice=True), 4200, 6),
]

if __name__ == "__main__":
    imgs = [render(**s) for s, _, _ in STATES]
    frames, durations = [], []
    for i, (img, (_, hold, fade)) in enumerate(zip(imgs, STATES)):
        frames.append(img); durations.append(hold)
        nxt = imgs[(i + 1) % len(imgs)]
        for j in range(1, fade + 1):
            frames.append(Image.blend(img, nxt, j / (fade + 1))); durations.append(60)
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    out = os.path.join(ROOT, "docs", "assets", "surface_to_profile.gif")
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    imgs[-1].save(os.path.join(ROOT, "docs", "assets", "surface_to_profile.png"))    # still frame, for reduced-motion and print
    print(out, f"{os.path.getsize(out) / 1e6:.2f} MB", len(frames), "frames")
