"""Is the direction statistic ACTIONABLE? Does TE asymmetry predict which way
forecasting actually pays?

Every other system in the registry has reverse-direction TE of exactly zero, so
"did the method get the direction right" is a coin flip nobody can fail
interestingly. The `lag_bidir_*` systems couple BOTH ways at different lags and
strengths, spanning strongly x->y, through exactly symmetric, to strongly y->x,
with exact analytic TE in both directions.

That turns direction into a graded question, so the test becomes a correlation
rather than a tick-box:

    does  TE(x->y) - TE(y->x)   predict   gain(x->y) - gain(y->x)  ?

where gain(a->b) is the MSE improvement from adding a's past to a forecast of b
that already uses b's own past. The symmetric system is a built-in null: both
directions must gain equally there, and any method reporting asymmetry is wrong.

Baselines, both of which work on linear-Gaussian data (that is the point --
these systems are a sanity check, not the demonstration): VAR/Granger TE
asymmetry, and lagged cross-correlation asymmetry. Note the CCF is NOT
symmetric in the two series once lagged, so it is a real competitor here.

Stage 1 (GPU, ~2 min/fit) runs TENDE in both directions and caches the
matrices; stage 2 (CPU, seconds) does the forecasting and the analysis.

    python experiments/directionality.py --detect  --out results/directionality
    python experiments/directionality.py --forecast --out results/directionality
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

SYSTEMS = [n for n in REGISTRY if n.startswith("lag_bidir_")]


def design(src, tgt, lags, l_own, K):
    """Predict tgt[t] from l_own of its own lags plus the given source lags."""
    s, t = np.asarray(src).ravel()[:, None], np.asarray(tgt).ravel()[:, None]
    T, m = len(t), max(K, l_own)
    y = t[m:, 0]
    Z = np.concatenate([t[m - j:T - j] for j in range(1, l_own + 1)], axis=1)
    if not lags:
        return Z, y
    return np.concatenate([Z] + [s[m - j:T - j] for j in lags], axis=1), y


def ridge_mse(X, y, n_in, n_train, alphas):
    from sklearn.linear_model import Ridge
    Xtr, ytr = X[:n_in], y[:n_in]
    Xva, yva = X[n_in:n_train], y[n_in:n_train]
    Xte, yte = X[n_train:], y[n_train:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    best = (np.inf, alphas[0])
    for a in alphas:
        m = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
        v = float(np.mean((m.predict((Xva - mu) / sd) - yva) ** 2))
        if v < best[0]:
            best = (v, a)
    m = Ridge(alpha=best[1]).fit((Xtr - mu) / sd, ytr)
    return float(np.mean((m.predict((Xte - mu) / sd) - yte) ** 2))


def detect(args) -> None:
    """Stage 1: TENDE in both directions, cached per system."""
    from tende import transfer_entropy_profile

    for name in args.systems:
        path = args.out / f"te_{name}.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        for seed in range(args.seeds):
            if str(seed) in cache and not args.overwrite:
                print(f"  {name}|{seed}: cached"); continue
            src, tgt, _, _ = get_system(name, args.n_train + args.test_size, seed)
            s = np.asarray(src).ravel()[:args.n_train]
            t = np.asarray(tgt).ravel()[:args.n_train]
            t0 = time.time()
            fwd = transfer_entropy_profile(s, t, max_k=args.max_k, max_l=args.max_l,
                                           epochs=args.epochs, seed=seed)
            rev = transfer_entropy_profile(t, s, max_k=args.max_k, max_l=args.max_l,
                                           epochs=args.epochs, seed=seed)
            cache[str(seed)] = dict(fwd=fwd.tolist(), rev=rev.tolist(),
                                    minutes=(time.time() - t0) / 60)
            path.write_text(json.dumps(cache))
            print(f"  {name}|{seed}: TE_xy={np.max(fwd):.4f} TE_yx={np.max(rev):.4f}"
                  f"  ({cache[str(seed)]['minutes']:.1f}m)", flush=True)


def forecast(args) -> None:
    """Stage 2: forecast both ways, then ask what predicts the asymmetry."""
    import csv

    from scipy import stats

    from tende.baselines import var_estimate

    alphas = np.logspace(-4, 4, 17)
    n_in = args.n_train - int(0.2 * args.n_train)
    rows = []

    for name in args.systems:
        path = args.out / f"te_{name}.json"
        if not path.exists():
            print(f"  no TE cache for {name}; run --detect first"); continue
        cache = json.loads(path.read_text())
        for seed in range(args.seeds):
            if str(seed) not in cache:
                continue
            src, tgt, _, _ = get_system(name, args.n_train + args.test_size, seed)
            s, t = np.asarray(src).ravel(), np.asarray(tgt).ravel()

            def gain(a, b):
                """MSE improvement from adding a's past to a forecast of b."""
                lags = list(range(1, args.max_k + 1))
                X0, y0 = design(a, b, [], args.max_l, args.max_k)
                X1, y1 = design(a, b, lags, args.max_l, args.max_k)
                base = ridge_mse(X0, y0, n_in, args.n_train, alphas)
                with_src = ridge_mse(X1, y1, n_in, args.n_train, alphas)
                return 100 * (base - with_src) / base

            g_xy, g_yx = gain(s, t), gain(t, s)
            fwd, rev = np.array(cache[str(seed)]["fwd"]), np.array(cache[str(seed)]["rev"])
            ccf = (max(abs(np.corrcoef(t[k:], s[:-k])[0, 1])
                       for k in range(1, args.max_k + 1))
                   - max(abs(np.corrcoef(s[k:], t[:-k])[0, 1])
                         for k in range(1, args.max_k + 1)))
            rows.append(dict(
                system=name, seed=seed,
                true_asym=(REGISTRY[name].gt(args.max_k, args.max_l)
                           - REGISTRY[name].reverse_gt(args.max_k, args.max_l)),
                tende_asym=float(fwd.max() - rev.max()),
                var_asym=float(var_estimate(s, t, k=args.max_k, l=args.max_l)
                               - var_estimate(t, s, k=args.max_k, l=args.max_l)),
                ccf_asym=float(ccf),
                gain_xy=g_xy, gain_yx=g_yx, gain_asym=g_xy - g_yx))
            print(f"  {name}|{seed}: gain x->y {g_xy:5.1f}%  y->x {g_yx:5.1f}%"
                  f"   TE asym {rows[-1]['tende_asym']:+.4f}", flush=True)

    out = args.out / "directionality.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")
    analyse(rows, args)


def analyse(rows, args):
    import collections

    from scipy import stats

    print("\n=== per system: does the forecast gain follow the true asymmetry? ===")
    print(f"  {'system':22s}{'true asym':>11s}{'gain x->y':>11s}{'gain y->x':>11s}"
          f"{'gain asym':>11s}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["system"]].append(r)
    for s in args.systems:
        g = by.get(s, [])
        if not g:
            continue
        f = lambda k: np.mean([r[k] for r in g])
        print(f"  {s:22s}{f('true_asym'):11.4f}{f('gain_xy'):10.1f}%"
              f"{f('gain_yx'):10.1f}%{f('gain_asym'):+10.1f}")

    print("\n=== which asymmetry statistic predicts the forecasting asymmetry? ===")
    ga = np.array([r["gain_asym"] for r in rows])
    print(f"  {'statistic':14s}{'pearson r':>11s}{'spearman':>10s}{'sign agree':>12s}")
    for key, label in (("true_asym", "true TE"), ("tende_asym", "TENDE"),
                       ("var_asym", "VAR"), ("ccf_asym", "cross-corr")):
        v = np.array([r[key] for r in rows])
        sign = np.mean([(np.sign(a) == np.sign(b)) or abs(a) < 1e-3
                        for a, b in zip(v, ga)])
        print(f"  {label:14s}{stats.pearsonr(v, ga).statistic:11.3f}"
              f"{stats.spearmanr(v, ga).statistic:10.3f}{100*sign:11.0f}%")
    print("\n  'true TE' is the ceiling: how well the ANALYTIC asymmetry predicts")
    print("  the realised forecasting asymmetry. A method matching it has")
    print("  extracted everything the quantity contains.")
    plot(rows, args)


def plot(rows, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tende.viz import INK, INK_MUTED, PALETTE, SURFACE, style

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor=SURFACE)
    ga = np.array([r["gain_asym"] for r in rows])
    systems = sorted({r["system"] for r in rows})
    for ax, (key, label) in zip(axes, (("tende_asym", "TENDE"),
                                       ("var_asym", "VAR/Granger"),
                                       ("ccf_asym", "cross-correlation"))):
        for i, s in enumerate(systems):
            sel = [j for j, r in enumerate(rows) if r["system"] == s]
            ax.scatter([rows[j][key] for j in sel], ga[sel], s=42,
                       color=PALETTE[i % len(PALETTE)], ec=SURFACE, lw=0.7,
                       label=s.replace("lag_bidir_", ""), zorder=3)
        ax.axhline(0, color=INK_MUTED, lw=0.9)
        ax.axvline(0, color=INK_MUTED, lw=0.9)
        ax.set_xlabel(f"{label} asymmetry", color=INK, fontsize=9.5)
        ax.set_title(label, color=INK, fontsize=10)
        style(ax)
    axes[0].set_ylabel("forecasting gain asymmetry\n(x→y minus y→x, pp)",
                       color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Does the estimated direction predict which way forecasting "
                 "actually pays?\n(the symmetric system sits at the origin — "
                 "both directions gain equally)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    p = args.out / "directionality.png"
    fig.savefig(p, dpi=180, facecolor=SURFACE)
    print(f"  wrote {p}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=SYSTEMS)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--detect", action="store_true")
    p.add_argument("--forecast", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/directionality"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.detect or args.forecast):
        args.detect = args.forecast = True
    if args.detect:
        detect(args)
    if args.forecast:
        forecast(args)


if __name__ == "__main__":
    main()
