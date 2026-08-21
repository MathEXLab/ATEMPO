"""Nonstationary benchmark: can per-window training track a changing delay?

A globally-trained model cannot — an earlier experiment showed the local
(window x lag) surface of a single model sitting at one delay throughout, even
though the true delay switched midway. The natural fix is to stop asking one
model to represent two regimes: cut the series into windows and fit an
independent estimator on each.

System: `drifting_delay_system`, where the causal delay switches from m_early
to m_late partway through. Within each regime the analytic profile is a clean
step at that regime's delay, so each window has an unambiguous right answer —
except the window straddling the switch, which genuinely contains both and is
reported separately.

Two arms:
    windowed   one estimator per window, trained on that window only  (ours)
    global     one estimator on the whole series          (the earlier failure)

Windows must be large enough to train on: detection is unreliable below ~1000
samples, so the default is 4000 per window.

    python experiments/nonstationary.py --out results/nonstationary
    python experiments/nonstationary.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende import transfer_entropy_profile  # noqa: E402
from tende.metrics import detect_lags, marginal_gains  # noqa: E402
from tende_datasets.lagged import (  # noqa: E402
    drifting_delay_ground_truth,
    drifting_delay_system,
)


def fit_window(src, tgt, K, L, epochs, seed):
    """TE profile and detected lag for one window, trained on it alone."""
    M = transfer_entropy_profile(src, tgt, max_k=K, max_l=L, epochs=epochs, seed=seed)
    prof = M[:, 0]
    dte = marginal_gains(M).mean(axis=1)
    found = detect_lags(M)
    return dict(profile=prof.tolist(), dte=dte.tolist(),
                detected=found, argmax_lag=int(np.argmax(dte)) + 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-windows", type=int, default=7)
    p.add_argument("--window", type=int, nargs="+", default=[4000],
                   help="samples per window; pass several to sweep")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--m-early", type=int, default=2)
    p.add_argument("--m-late", type=int, default=5)
    p.add_argument("--max-k", type=int, default=7)
    p.add_argument("--max-l", type=int, default=2)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/nonstationary"))
    args = p.parse_args()
    if args.quick:
        args.n_windows, args.window, args.epochs = 3, 1200, 40

    args.out.mkdir(parents=True, exist_ok=True)
    sweep, t0 = [], time.time()

    for W in args.window:
        for seed in range(args.seeds):
            n = args.n_windows * W
            x, y, delay = drifting_delay_system(n, m_early=args.m_early,
                                                m_late=args.m_late, seed=seed)
            switch = int(np.argmax(delay != delay[0]))
            print(f"\n=== window {W} samples, seed {seed} "
                  f"({n} total, switch at t={switch}) ===", flush=True)

            windows = []
            for w in range(args.n_windows):
                lo, hi = w * W, (w + 1) * W
                true_here = sorted(set(delay[lo:hi].tolist()))
                straddles = len(true_here) > 1
                res = fit_window(x[lo:hi], y[lo:hi], args.max_k, args.max_l,
                                 args.epochs, seed)
                res.update(window=w, lo=lo, hi=hi, true_lags=true_here,
                           straddles_switch=straddles,
                           correct=(not straddles
                                    and res["argmax_lag"] == true_here[0]))
                windows.append(res)
                flag = "STRADDLES" if straddles else ("OK  " if res["correct"] else "MISS")
                print(f"  w{w} [{lo:6d}:{hi:6d}] true {str(true_here):8s} "
                      f"argmax k={res['argmax_lag']} detected {str(res['detected']):10s} {flag}",
                      flush=True)

            stat = [w for w in windows if not w["straddles_switch"]]
            acc = float(np.mean([w["correct"] for w in stat])) if stat else float("nan")
            g = fit_window(x, y, args.max_k, args.max_l, args.epochs, seed)
            print(f"  -> windowed accuracy {acc:.0%} ({sum(w['correct'] for w in stat)}"
                  f"/{len(stat)});  global model k={g['argmax_lag']}", flush=True)
            sweep.append(dict(window=W, seed=seed, n=n, switch=switch,
                              accuracy=acc, windows=windows, global_fit=g,
                              series=None))
            with open(args.out / "nonstationary.json", "w") as f:
                json.dump(dict(config=vars(args) | {"out": str(args.out),
                                                    "window": args.window},
                               sweep=sweep), f, indent=2, default=str)

    print(f"\n=== accuracy vs window size ===")
    for W in args.window:
        accs = [r["accuracy"] for r in sweep if r["window"] == W]
        print(f"  window {W:6d}: {np.mean(accs):.0%}  "
              f"(seeds: {['%.0f%%' % (100*a) for a in accs]})")
    print(f"\ntotal {(time.time()-t0)/60:.0f}m")
    print(f"  wrote {args.out/'nonstationary.json'}")
    plot_sweep(sweep, args)
    return


def plot(out, x, y, delay, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tende.viz import GRID, INK, INK_MUTED, PALETTE, SEQUENTIAL, SURFACE, style
    from matplotlib.colors import LinearSegmentedColormap

    W = out["config"]["window"]
    nw = len(out["windows"])
    ks = np.arange(1, out["config"]["max_k"] + 1)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[1, 1.1, 1.4]))

    # A: the series, with the regime change marked
    step = max(1, len(x) // 3000)
    t = np.arange(0, len(x), step)
    axes[0].plot(t, x[::step], lw=0.5, color=PALETTE[0], alpha=0.8, label="source")
    axes[0].plot(t, y[::step], lw=0.5, color=PALETTE[5], alpha=0.8, label="target")
    axes[0].axvline(out["switch"], color=INK, lw=2, ls="--")
    axes[0].annotate(f"delay {args.m_early} → {args.m_late}", (out["switch"], 0),
                     xytext=(8, 0), textcoords="offset points", fontsize=9, color=INK)
    for w in range(nw):
        axes[0].axvline(w * W, color=GRID, lw=1)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, ncol=2, loc="upper left")
    axes[0].set_title("A   nonstationary system: the causal delay switches midway",
                      color=INK, fontsize=11, loc="left")
    style(axes[0])

    # B: detected lag per window vs truth
    centres = [(w["lo"] + w["hi"]) / 2 for w in out["windows"]]
    axes[1].step(np.arange(len(delay)), delay, where="post", color=INK, ls="--",
                 lw=1.8, label="true delay")
    for w, cx in zip(out["windows"], centres):
        c = INK_MUTED if w["straddles_switch"] else (
            PALETTE[1] if w["correct"] else PALETTE[5])
        axes[1].plot([w["lo"], w["hi"]], [w["argmax_lag"]] * 2, lw=4, color=c,
                     solid_capstyle="butt", zorder=4)
        axes[1].annotate(f"k={w['argmax_lag']}", (cx, w["argmax_lag"]), xytext=(0, 6),
                         textcoords="offset points", ha="center", fontsize=8, color=c)
    g = out["global_fit"]["argmax_lag"]
    axes[1].axhline(g, color=PALETTE[2], lw=2, ls=":",
                    label=f"single global model: k={g}")
    axes[1].axvline(out["switch"], color=INK, lw=2, ls="--")
    axes[1].set_ylabel("delay", color=INK, fontsize=9)
    axes[1].set_yticks(ks)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    axes[1].set_title("B   recovered delay per window (green = correct, grey = window "
                      "spans the switch)", color=INK, fontsize=11, loc="left")
    style(axes[1])

    # C: marginal gain per window as a heatmap — the ridge should move
    D = np.array([w["dte"] for w in out["windows"]])
    im = axes[2].imshow(D.T, origin="lower", aspect="auto", cmap=
                        LinearSegmentedColormap.from_list("s", SEQUENTIAL),
                        extent=(0, nw, 0.5, len(ks) + 0.5))
    axes[2].step([0, out["switch"] / W, out["switch"] / W, nw],
                 [args.m_early, args.m_early, args.m_late, args.m_late],
                 where="post", color="w", lw=2.5, ls="--", label="true delay")
    axes[2].set_yticks(ks)
    axes[2].set_xticks(np.arange(nw) + 0.5, [str(w) for w in range(nw)])
    axes[2].set_xlabel("window", color=INK, fontsize=9)
    axes[2].set_ylabel("k (source lag)", color=INK, fontsize=9)
    axes[2].set_title("C   new information added by lag k, per window — the ridge "
                      "tracks the delay", color=INK, fontsize=11, loc="left")
    axes[2].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.colorbar(im, ax=axes[2], shrink=0.85).outline.set_visible(False)
    style(axes[2], grid_axis=None)

    fig.tight_layout()
    path = args.out / "nonstationary.png"
    fig.savefig(path, dpi=170, facecolor=SURFACE)
    print(f"  wrote {path}")



def plot_sweep(sweep, args):
    """Accuracy against window size, plus the recovered delay per window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tende.viz import INK, INK_MUTED, PALETTE, SURFACE, style

    sizes = sorted({r["window"] for r in sweep})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor=SURFACE,
                                 gridspec_kw=dict(width_ratios=[1, 1.5]))

    mu = [np.mean([r["accuracy"] for r in sweep if r["window"] == W]) for W in sizes]
    sd = [np.std([r["accuracy"] for r in sweep if r["window"] == W]) for W in sizes]
    a1.errorbar(sizes, [100 * m for m in mu], yerr=[100 * s for s in sd],
                marker="o", ms=8, lw=2, color=PALETTE[0], mec=SURFACE, mew=1.2,
                capsize=3)
    a1.axhline(100, color=INK_MUTED, ls=":", lw=1)
    a1.set_xscale("log")
    a1.set_xticks(sizes, [str(s) for s in sizes])
    a1.set_xlabel("samples per window", color=INK, fontsize=9)
    a1.set_ylabel("windows with the delay recovered (%)", color=INK, fontsize=9)
    a1.set_ylim(-5, 108)
    a1.set_title("A   where windowing breaks", color=INK, fontsize=11, loc="left")
    style(a1)

    for j, W in enumerate(sizes):
        runs = [r for r in sweep if r["window"] == W]
        for r in runs:
            for w in r["windows"]:
                c = (INK_MUTED if w["straddles_switch"]
                     else (PALETTE[1] if w["correct"] else PALETTE[5]))
                a2.scatter(j + (w["window"] - args.n_windows / 2) * 0.06,
                           w["argmax_lag"], s=26, color=c, edgecolor=SURFACE,
                           lw=0.6, zorder=3)
    a2.axhline(args.m_early, color=INK, ls="--", lw=1.2)
    a2.axhline(args.m_late, color=INK, ls="--", lw=1.2)
    a2.annotate(f"true delays {args.m_early} and {args.m_late}",
                (len(sizes) - 0.5, args.m_late), xytext=(-4, 8),
                textcoords="offset points", ha="right", fontsize=8, color=INK)
    a2.set_xticks(range(len(sizes)), [str(s) for s in sizes])
    a2.set_yticks(range(1, args.max_k + 1))
    a2.set_xlabel("samples per window", color=INK, fontsize=9)
    a2.set_ylabel("recovered delay", color=INK, fontsize=9)
    a2.set_title("B   every window (green correct, red wrong, grey spans the switch)",
                 color=INK, fontsize=11, loc="left")
    style(a2)

    fig.suptitle("Per-window lag recovery degrades as windows shrink below the "
                 "estimator's sample-size floor", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = args.out / "nonstationary_sweep.png"
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    print(f"  wrote {path}")

if __name__ == "__main__":
    main()
