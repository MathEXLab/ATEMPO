"""Does the POSITION of a lookback window matter, at equal width?

The kitchen-sink comparison is confounded: `all_lags` has more features than
`detected`, so any gap can be blamed on capacity or regularisation — and when
we tuned the forecaster properly, most of the gap on the nonlinear systems
duly evaporated.

This removes the confound by construction. Every arm gets a window of the SAME
width W, so identical feature count, identical model, identical tuning budget.
Only where the window sits differs:

    win_detected   [k_hat-W+1 .. k_hat]   ending at the lag TENDE found
    win_k1         [1 .. W]               what practitioners actually do
    win_random     random start           the cost of guessing

The causal lag is planted at k* = 20, so for W < 20 the k=1 window CANNOT
contain it. No amount of regularisation invents information that is not in the
feature set, which is exactly why this test cannot be explained away.

Two systems, differing only in the driver's AR coefficient:

    lag_linear_m20      b_y = 0.0   TE(k) is EXACTLY 0 for k < 20 (Lyapunov),
                                    so a non-containing window is worthless
    lag_linear_m20_ar   b_y = 0.4   the driver is autocorrelated, so nearby
                                    lags proxy for the causal one and the
                                    penalty for missing it is softer

Predictions, both falsifiable:
  1. at b_y = 0, win_k1 ~= own_past for every W < 20
  2. at W >= k*, the detected and k=1 windows are the SAME feature set, so the
     curves must meet exactly. If they do not, this harness is broken.

The forecaster is Ridge, not an MLP: the systems are linear-Gaussian, so this
is the correct model class and the penalty is tuned on a validation split.
Architecture cannot be blamed for the outcome.

Stage 1 (GPU, ~2 min/fit) detects k_hat and caches it; stage 2 (CPU, seconds)
runs the windows. Run stage 1 once, then iterate on stage 2 freely.

    python experiments/window_position.py --detect --out results/window_position
    python experiments/window_position.py --forecast --out results/window_position
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende_datasets import REGISTRY, get_system  # noqa: E402

# every linear system in the registry; the nonlinear ones are excluded on
# purpose — §4.9 showed the MLP's hyperparameter sensitivity swamps the effect
# being measured, and Ridge is the correct model class for these.
SYSTEMS = [n for n, s in REGISTRY.items() if s.family == "linear"]

# the lag grid has to reach past the planted delay: 30 for the long-delay pair
# (whose detections are already cached at that K), 10 elsewhere.
MAX_K = {"lag_linear_m20": 30, "lag_linear_m20_ar": 30}


def max_k_for(name, args) -> int:
    return MAX_K.get(name, args.max_k)


def widths_for(name, args) -> list[int]:
    """Every width from 1 to K unless the caller pinned a list."""
    return args.widths or list(range(1, max_k_for(name, args) + 1))


def design(src, tgt, lags, l_tgt, K):
    """Predict tgt[t] from l_tgt of its own lags plus the given source lags."""
    s, t = np.asarray(src), np.asarray(tgt)
    s = s[:, None] if s.ndim == 1 else s
    t = t[:, None] if t.ndim == 1 else t
    T, m = len(t), max(K, l_tgt)
    y = t[m:, 0]
    Z = np.concatenate([t[m - j:T - j] for j in range(1, l_tgt + 1)], axis=1)
    if not lags:
        return Z, y
    return np.concatenate([Z] + [s[m - j:T - j] for j in lags], axis=1), y


def window(start, W, K):
    """Width-W window of consecutive lags beginning at `start`, clipped to K."""
    start = max(1, min(start, K - W + 1))
    return list(range(start, start + W))


def score(X, y, n_in, n_train, alphas):
    """Ridge with the penalty chosen on a validation split carved out of train.
    Returns test MSE at the validation-selected alpha."""
    from sklearn.linear_model import Ridge

    Xtr, ytr = X[:n_in], y[:n_in]
    Xva, yva = X[n_in:n_train], y[n_in:n_train]
    Xte, yte = X[n_train:], y[n_train:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    best = (np.inf, None)
    for a in alphas:
        m = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
        v = float(np.mean((m.predict((Xva - mu) / sd) - yva) ** 2))
        if v < best[0]:
            best = (v, a)
    m = Ridge(alpha=best[1]).fit((Xtr - mu) / sd, ytr)
    return float(np.mean((m.predict((Xte - mu) / sd) - yte) ** 2))


def detect(args) -> None:
    """Stage 1: run the estimator at max_k = K and cache the detected lag."""
    from tende import transfer_entropy_profile
    from tende.metrics import marginal_gains

    # one cache file per system, so systems can be sharded across GPUs without
    # two processes racing on the same file
    for sysname in args.systems:
        path = args.out / f"detected_{sysname}.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        true_lags = list(REGISTRY[sysname].true_lags)
        K = max_k_for(sysname, args)
        for seed in range(args.seeds):
            key = f"{sysname}|{seed}"
            if key in cache and not args.overwrite:
                print(f"  {key}: cached k_hat={cache[key]['k_hat']}")
                continue
            src, tgt, _, _ = get_system(sysname, args.n_train + args.test_size, seed)
            t0 = time.time()
            # detection sees the TRAINING SPLIT ONLY
            M = transfer_entropy_profile(np.asarray(src)[:args.n_train],
                                         np.asarray(tgt)[:args.n_train],
                                         max_k=K, max_l=args.max_l,
                                         epochs=args.epochs, seed=seed)
            d = marginal_gains(M).mean(axis=1)
            # the window is anchored on the single strongest lag; on the
            # multi-lag systems any planted delay counts as a hit
            k_hat = int(np.argmax(d)) + 1
            cache[key] = dict(k_hat=k_hat, true_lags=true_lags, max_k=K,
                              correct=k_hat in true_lags,
                              dte=[float(v) for v in d],
                              minutes=(time.time() - t0) / 60)
            path.write_text(json.dumps(cache, indent=1))
            print(f"  {key}: k_hat={k_hat} (true {true_lags}) "
                  f"{'OK' if k_hat in true_lags else 'MISS'} "
                  f"{cache[key]['minutes']:.1f}m", flush=True)
    n = [v["correct"] for v in load_detected(args).values()]
    print(f"\ndetected correctly in {sum(n)}/{len(n)} runs -> {args.out}")


def load_detected(args) -> dict:
    """Pool the per-system detection caches."""
    cache = {}
    for f in sorted(args.out.glob("detected_*.json")):
        cache.update(json.loads(f.read_text()))
    return cache


def forecast(args) -> None:
    """Stage 2: equal-width windows at different positions."""
    import csv

    cache = load_detected(args)
    alphas = np.logspace(-4, 4, 17)
    rng = np.random.default_rng(0)
    n_in = args.n_train - int(args.val_frac * args.n_train)
    rows = []

    for sysname in args.systems:
        K = max_k_for(sysname, args)
        true_lags = set(REGISTRY[sysname].true_lags)
        for seed in range(args.seeds):
            key = f"{sysname}|{seed}"
            if key not in cache:
                print(f"  skipping {key}: no detection cached"); continue
            k_hat = cache[key]["k_hat"]
            src, tgt, _, _ = get_system(sysname, args.n_train + args.test_size, seed)

            def run(lags):
                X, y = design(src, tgt, lags, args.max_l, K)
                return score(X, y, n_in, args.n_train, alphas), X.shape[1]

            base, basep = run([])
            allmse, allp = run(list(range(1, K + 1)))
            add = lambda arm, W, lags, mse, p, **kw: rows.append(dict(
                system=sysname, seed=seed, arm=arm, width=W, max_k=K,
                lags=";".join(map(str, lags)) if lags else "",
                n_features=p, mse=mse, improvement_pct=100 * (base - mse) / base,
                k_hat=k_hat, true_lags=";".join(map(str, sorted(true_lags))),
                **kw))
            hit = lambda lags: bool(true_lags & set(lags))
            add("own_past", 0, [], base, basep, contains_true=False)
            add("all_lags", K, list(range(1, K + 1)), allmse, allp,
                contains_true=True)

            # oracle anchors on the LARGEST true lag: a window ending there
            # and extending backwards can cover every planted delay once W is
            # wide enough, which is the best a window of that width can do
            k_true = max(true_lags)
            for W in widths_for(sysname, args):
                for arm, start in (("win_detected", k_hat - W + 1),
                                   ("win_oracle", k_true - W + 1),
                                   ("win_k1", 1)):
                    lags = window(start, W, K)
                    mse, p = run(lags)
                    add(arm, W, lags, mse, p, contains_true=hit(lags))
                for r in range(args.random_draws):
                    lags = window(int(rng.integers(1, K - W + 2)), W, K)
                    mse, p = run(lags)
                    add("win_random", W, lags, mse, p,
                        contains_true=hit(lags), draw=r)
            print(f"  {key} k_hat={k_hat} (true {sorted(true_lags)}) K={K}: done",
                  flush=True)

    out = args.out / "window_position.csv"
    with open(out, "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")
    summarize(rows, args)


def anchors(args) -> None:
    """How much does it cost to anchor the window in the WRONG place?

    The main experiment compares two anchors: k_hat (right) and 1 (maximally
    wrong). This fills in everything between, sweeping the anchor a over the
    whole lag grid at several widths, so the tolerance around the true lag can
    be read off directly.

    The window [a-W+1 .. a] ends at a, so it contains k* iff
    k* <= a <= k*+W-1: overshooting the anchor is forgiven by width, but
    UNDERSHOOTING is not recoverable at any width. Placing the anchor 'halfway'
    is an undershoot, and on a sharp delay it should cost the entire benefit.
    """
    import csv

    alphas = np.logspace(-4, 4, 17)
    n_in = args.n_train - int(args.val_frac * args.n_train)
    rows = []
    for sysname in args.systems:
        K = max_k_for(sysname, args)
        true_lags = sorted(REGISTRY[sysname].true_lags)
        for seed in range(args.seeds):
            src, tgt, _, _ = get_system(sysname, args.n_train + args.test_size, seed)

            def run(lags):
                X, y = design(src, tgt, lags, args.max_l, K)
                return score(X, y, n_in, args.n_train, alphas)

            base = run([])
            for W in args.anchor_widths:
                for a in range(1, K + 1):
                    lags = window(a - W + 1, W, K)
                    mse = run(lags)
                    rows.append(dict(
                        system=sysname, seed=seed, width=W, anchor=a,
                        lags=";".join(map(str, lags)), mse=mse,
                        improvement_pct=100 * (base - mse) / base,
                        contains_true=bool(set(true_lags) & set(lags)),
                        true_lags=";".join(map(str, true_lags)), max_k=K))
            print(f"  {sysname}|{seed}: anchor sweep done", flush=True)

    out = args.out / "anchor_sweep.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")
    summarize_anchors(rows, args)


def summarize_anchors(rows, args):
    import collections

    print("\n=== cost of anchoring the window away from the true lag ===")
    print("   improvement (%) by anchor position, at width W=1\n")
    for s in args.systems:
        sub = [r for r in rows if r["system"] == s and r["width"] == 1]
        if not sub:
            continue
        tl = sorted(REGISTRY[s].true_lags)
        g = collections.defaultdict(list)
        for r in sub:
            g[r["anchor"]].append(r["improvement_pct"])
        best = max(g, key=lambda a: np.mean(g[a]))
        peak = np.mean(g[best])
        # how far can the anchor stray before half the benefit is lost?
        ok = [a for a in g if np.mean(g[a]) >= 0.5 * peak]
        half = [a for a in g if np.mean(g[a]) >= 0.5 * peak and a not in tl]
        print(f"  {s:20s} true {str(tl):9s} peak at a={best} ({peak:.1f}%)")
        print(f"    {'anchor a':>9s}: " + "".join(
            f"{a:>6d}" for a in sorted(g)[:min(len(g), 24)]))
        print(f"    {'imp %':>9s}: " + "".join(
            f"{np.mean(g[a]):6.1f}" for a in sorted(g)[:min(len(g), 24)]))
        print(f"    anchors within 50% of peak: {sorted(ok)}"
              f"{' (only the true lags)' if not half else ''}")

    print("\n=== is the anchor error symmetric? (mean improvement, by offset "
          "a - k*, single-delay systems) ===")
    print(f"  {'system':20s}{'W':>3s}" + "".join(
        f"{f'{o:+d}':>8s}" for o in (-5, -2, -1, 0, 1, 2, 5)))
    for s in args.systems:
        tl = sorted(REGISTRY[s].true_lags)
        if len(tl) != 1:
            continue
        k = tl[0]
        for W in args.anchor_widths:
            g = collections.defaultdict(list)
            for r in rows:
                if r["system"] == s and r["width"] == W:
                    g[r["anchor"] - k].append(r["improvement_pct"])
            cells = "".join(f"{np.mean(g[o]):8.1f}" if o in g else f"{'-':>8s}"
                            for o in (-5, -2, -1, 0, 1, 2, 5))
            print(f"  {s:20s}{W:3d}{cells}")
    print("\n  Overshoot (a > k*) is forgiven while a - k* < W, because the")
    print("  window still reaches back to k*. Undershoot (a < k*) is not")
    print("  recoverable at any width: the window ends before the causal lag.")
    plot_anchors(rows, args)


def plot_anchors(rows, args):
    import collections

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tende.viz import INK, INK_MUTED, PALETTE, SURFACE, style

    systems = [s for s in args.systems if any(r["system"] == s for r in rows)]
    ncol = min(4, len(systems))
    nrow = int(np.ceil(len(systems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow),
                             facecolor=SURFACE, squeeze=False)
    axes = axes.ravel()
    for ax, s in zip(axes, systems):
        for i, W in enumerate(args.anchor_widths):
            g = collections.defaultdict(list)
            for r in rows:
                if r["system"] == s and r["width"] == W:
                    g[r["anchor"]].append(r["improvement_pct"])
            xs = sorted(g)
            ax.plot(xs, [np.mean(g[a]) for a in xs], "-o", ms=3, lw=1.6,
                    color=PALETTE[i % len(PALETTE)], mec=SURFACE, mew=0.5,
                    label=f"W={W}", zorder=3)
        for k in REGISTRY[s].true_lags:
            ax.axvline(k, color=INK_MUTED, ls=":", lw=1.2)
        ax.set_title(f"{s}\ntrue lags {list(REGISTRY[s].true_lags)}",
                     color=INK, fontsize=9.5)
        ax.set_xlabel("anchor position a (window ends here)", color=INK, fontsize=9)
        style(ax)
    for ax in axes[len(systems):]:
        ax.set_visible(False)
    axes[0].set_ylabel("MSE improvement over\nown-past-only (%)",
                       color=INK, fontsize=9)
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, fontsize=9, labelcolor=INK,
               loc="lower center", ncol=len(args.anchor_widths))
    fig.suptitle("Cost of anchoring the window in the wrong place\n"
                 "(dotted verticals mark the true lags; undershooting the "
                 "anchor is unrecoverable, overshooting is forgiven by width)",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    path = args.out / "anchor_sweep.png"
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    print(f"  wrote {path}")


def summarize(rows, args):
    """Per-system width tables, plus one pooled table written to CSV."""
    import collections
    import csv

    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    table = []
    print("\n=== MSE improvement over own-past-only (%), by window position ===")
    for s in args.systems:
        sub = [r for r in rows if r["system"] == s]
        if not sub:
            continue
        K = sub[0]["max_k"]
        tl = sorted(REGISTRY[s].true_lags)
        khats = sorted({r["k_hat"] for r in sub})
        print(f"\n  {s}   true lags {tl}, K={K}, k_hat={khats}")
        print(f"    {'W':>4s}{'detected':>11s}{'k=1':>11s}{'random':>16s}"
              f"{'gap':>9s}{'k=1 hits':>10s}")
        for W in widths_for(s, args):
            g = collections.defaultdict(list)
            for r in sub:
                if r["width"] == W and r["arm"].startswith("win"):
                    g[r["arm"]].append(r["improvement_pct"])
            det, k1 = mean(g["win_detected"]), mean(g["win_k1"])
            has = any(r["contains_true"] for r in sub
                      if r["width"] == W and r["arm"] == "win_k1")
            print(f"    {W:>4d}{det:10.1f}%{k1:10.1f}%"
                  f"{mean(g['win_random']):10.1f}% ±{np.std(g['win_random']):3.1f}"
                  f"{det - k1:+8.1f}{('yes' if has else 'no'):>10s}")
            table.append(dict(
                system=s, true_lags=";".join(map(str, tl)), max_k=K, width=W,
                win_detected=round(det, 2), win_k1=round(k1, 2),
                win_random=round(mean(g["win_random"]), 2),
                win_random_sd=round(float(np.std(g["win_random"])), 2),
                gap_detected_minus_k1=round(det - k1, 2),
                k1_contains_true_lag=has))
        ref = mean([r["improvement_pct"] for r in sub if r["arm"] == "all_lags"])
        print(f"    all {K} lags (p={sub[0]['n_features'] if False else K}"
              f" source lags): {ref:.1f}%")
        for row in table:
            if row["system"] == s:
                row["all_lags"] = round(ref, 2)

    out = args.out / "window_position_table.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    print(f"\nwrote {out}")

    # the headline is the advantage while the k=1 window cannot contain the
    # causal lag, i.e. every width below the smallest planted delay
    print("\n=== summary: mean gap (detected - k=1) over widths W < min(true lag) ===")
    print(f"  {'system':22s}{'true lags':>11s}{'K':>4s}{'W range':>10s}"
          f"{'mean gap':>11s}{'W=1 detected':>14s}{'all lags':>10s}")
    for s in args.systems:
        rs = [r for r in table if r["system"] == s]
        if not rs:
            continue
        kmin = min(REGISTRY[s].true_lags)
        below = [r for r in rs if not r["k1_contains_true_lag"]]
        w1 = [r for r in rs if r["width"] == 1]
        print(f"  {s:22s}{rs[0]['true_lags']:>11s}{rs[0]['max_k']:4d}"
              f"{(f'1-{kmin-1}' if kmin > 1 else 'none'):>10s}"
              f"{mean([r['gap_detected_minus_k1'] for r in below]):10.1f}pp"
              f"{w1[0]['win_detected']:13.1f}%{rs[0]['all_lags']:9.1f}%")
    plot(rows, args)


def plot(rows, args):
    import collections

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tende.viz import INK, INK_MUTED, PALETTE, SURFACE, style

    systems = [s for s in args.systems if any(r["system"] == s for r in rows)]
    ncol = min(4, len(systems))
    nrow = int(np.ceil(len(systems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow),
                             facecolor=SURFACE, squeeze=False)
    axes = axes.ravel()
    series = [("win_detected", "window ending at detected lag", PALETTE[0]),
              ("win_k1", "window starting at k=1", PALETTE[3]),
              ("win_random", "window at random position", PALETTE[2])]

    for ax, s in zip(axes, systems):
        sub = [r for r in rows if r["system"] == s]
        k_true = REGISTRY[s].true_lags[0]
        for arm, label, color in series:
            g = collections.defaultdict(list)
            for r in sub:
                if r["arm"] == arm:
                    g[r["width"]].append(r["improvement_pct"])
            xs = sorted(g)
            mu = np.array([np.mean(g[w]) for w in xs])
            sd = np.array([np.std(g[w]) for w in xs])
            ax.plot(xs, mu, "-o", ms=5, lw=1.9, color=color, mec=SURFACE,
                    mew=0.8, label=label, zorder=3)
            ax.fill_between(xs, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)
        ref = np.mean([r["improvement_pct"] for r in sub if r["arm"] == "all_lags"])
        K = sub[0]["max_k"]
        ax.axhline(ref, color=INK_MUTED, ls="--", lw=1.2,
                   label=f"all {K} lags")
        for k in REGISTRY[s].true_lags:
            ax.axvline(k, color=INK_MUTED, ls=":", lw=1.2)
        ax.set_xlabel("window width W", color=INK, fontsize=9)
        ax.set_title(f"{s}\ntrue lags {list(REGISTRY[s].true_lags)}",
                     color=INK, fontsize=9.5)
        style(ax)
    for ax in axes[len(systems):]:
        ax.set_visible(False)
    axes[0].set_ylabel("MSE improvement over\nown-past-only (%)",
                       color=INK, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK,
               loc="lower center", ncol=4)
    fig.suptitle("At equal window width — equal features, equal model — only "
                 "window POSITION matters\n(dotted verticals mark the true "
                 "lags; the advantage lives entirely at W < min(true lag))",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    path = args.out / "window_position.png"
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    print(f"  wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=SYSTEMS)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-k", type=int, default=30)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--epochs", type=int, default=400)
    # default: every width from 1 to K. The dense sweep matters around k* --
    # on lag_linear_m20_ar the widths just below 20 are where the AR driver's
    # leakage lifts the k=1 window off zero, while lag_linear_m20 stays pinned
    # at exactly zero, and that contrast is the leakage measurement.
    p.add_argument("--widths", type=int, nargs="+", default=None)
    p.add_argument("--random-draws", type=int, default=5)
    p.add_argument("--detect", action="store_true", help="stage 1 (GPU)")
    p.add_argument("--forecast", action="store_true", help="stage 2 (CPU)")
    p.add_argument("--anchors", action="store_true",
                   help="sweep the window anchor over the whole lag grid, to "
                        "price a MISPLACED anchor rather than a wrong-width one")
    p.add_argument("--anchor-widths", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--overwrite", action="store_true", help="re-run detection")
    p.add_argument("--out", type=Path, default=Path("results/window_position"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.detect or args.forecast or args.anchors):
        args.detect = args.forecast = True
    if args.detect:
        detect(args)
    if args.forecast:
        forecast(args)
    if args.anchors:
        anchors(args)


if __name__ == "__main__":
    main()