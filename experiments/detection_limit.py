"""Where does lag detection break? A controlled coupling x window-size sweep.

Everything is held fixed except the two knobs that should matter: the strength
of the causal effect (coupling c, which sets the analytic marginal gain dTE at
the true lag) and the number of samples N. For each cell we record whether the
delay was recovered, then ask which scaling of (dTE, N) the detection rate is
a function of:

    dTE * N          total information in the window (nats)
    dTE * sqrt(N)    effect size against a 1/sqrt(N) estimator noise floor
    dTE^2 * N        the same, squared — the classic small-effect detection scale

If one of these is the right invariant, detection rate plotted against it will
COLLAPSE onto a single curve across every coupling; the others will fan out.
That is the test, and it is what makes the resulting threshold a rule rather
than a number for one system.

Fixed throughout: the stationary lagged linear-Gaussian system with a single
delay at k=3, max_k=6, max_l=1, 400 epochs, and one detection criterion
(argmax of the marginal gain).

    python experiments/detection_limit.py --out results/detection_limit
    python experiments/detection_limit.py --quick
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tende import transfer_entropy_profile  # noqa: E402
from tende.metrics import marginal_gains  # noqa: E402
from tende_datasets.lagged import (  # noqa: E402
    lagged_linear_gaussian_ground_truth,
    lagged_linear_gaussian_system,
)

TRUE_LAG = 3


def analytic_gain(c, K):
    """dTE at the true lag: the information the causal lag actually adds."""
    prof = [lagged_linear_gaussian_ground_truth(k, 1, couplings={TRUE_LAG: c})[1]
            for k in range(1, K + 1)]
    return float(np.diff(prof, prepend=0.0)[TRUE_LAG - 1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--couplings", type=float, nargs="+",
                   default=[0.5, 0.25, 0.15, 0.1])
    p.add_argument("--sizes", type=int, nargs="+", default=[250, 500, 1500, 4000])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=1)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--analyse", action="store_true",
                   help="skip fitting; pool every detection_limit*.csv under "
                        "--out and just run the analysis and figure")
    p.add_argument("--tag", default="", help="suffix for this shard's CSV")
    p.add_argument("--out", type=Path, default=Path("results/detection_limit"))
    args = p.parse_args()
    if args.quick:
        args.couplings, args.sizes, args.seeds, args.epochs = \
            [0.5, 0.15], [250, 1000], 1, 40

    args.out.mkdir(parents=True, exist_ok=True)

    if args.analyse:                       # pool the shards and report
        import glob as _glob
        rows = []
        for f in sorted(_glob.glob(str(args.out / "detection_limit*.csv"))):
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    rows.append(dict(
                        coupling=float(r["coupling"]), n=int(r["n"]),
                        seed=int(r["seed"]), dte_true=float(r["dte_true"]),
                        detected_lag=int(r["detected_lag"]),
                        correct=r["correct"] == "True",
                        info_total=float(r["info_total"]),
                        effect_size=float(r["effect_size"]),
                        effect_sq=float(r["effect_sq"])))
        if not rows:
            raise SystemExit(f"no CSVs under {args.out}")
        args.couplings = sorted({r["coupling"] for r in rows})
        args.sizes = sorted({r["n"] for r in rows})
        print(f"pooled {len(rows)} runs from {args.out}")
        analyse(rows, args)
        return

    csv_path = args.out / f"detection_limit{args.tag}.csv"
    rows, t0 = [], time.time()
    print(f"{len(args.couplings)}x{len(args.sizes)}x{args.seeds} = "
          f"{len(args.couplings)*len(args.sizes)*args.seeds} fits -> {csv_path}\n")

    for c in args.couplings:
        dte_true = analytic_gain(c, args.max_k)
        for N in args.sizes:
            for seed in range(args.seeds):
                x, y = lagged_linear_gaussian_system(
                    N, couplings={TRUE_LAG: c}, seed=seed)
                M = transfer_entropy_profile(y, x, max_k=args.max_k,
                                             max_l=args.max_l,
                                             epochs=args.epochs, seed=seed)
                dte = marginal_gains(M).mean(axis=1)
                k_hat = int(np.argmax(dte)) + 1
                ok = k_hat == TRUE_LAG
                rows.append(dict(
                    coupling=c, n=N, seed=seed, dte_true=dte_true,
                    detected_lag=k_hat, correct=bool(ok),
                    info_total=dte_true * N,
                    effect_size=dte_true * np.sqrt(N),
                    effect_sq=dte_true**2 * N))
                print(f"  c={c:<5} N={N:<5} seed{seed}: k={k_hat} "
                      f"{'OK ' if ok else 'MISS'}  dTE={dte_true:.5f} "
                      f"dTE*sqrtN={dte_true*np.sqrt(N):.2f}", flush=True)
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)

    print(f"\ntotal {(time.time()-t0)/60:.0f}m — wrote {csv_path}")
    if not args.tag:                       # a lone run analyses itself
        analyse(rows, args)


def analyse(rows, args):
    import collections

    print("\n=== detection rate (fraction of seeds recovering the true lag) ===")
    print(f"  {'dTE':>9s}{'c':>7s}" + "".join(f"{('N=%d' % n):>9s}" for n in args.sizes))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["coupling"], r["n"])].append(r["correct"])
    for c in args.couplings:
        d = [r["dte_true"] for r in rows if r["coupling"] == c][0]
        cells = "".join(f"{np.mean(by[(c, n)]):9.2f}" if by[(c, n)] else f"{'-':>9s}"
                        for n in args.sizes)
        print(f"  {d:9.5f}{c:7.2f}{cells}")

    # Which statistic separates success from failure most cleanly? The two
    # single-variable statistics are the controls: a genuine product law has to
    # beat "just count the samples" by more than the resolution of the sweep,
    # otherwise the composite is only inheriting N's explanatory power.
    print("\n=== which scaling explains it? ===")
    print(f"  {'statistic':14s}{'max failing':>13s}{'min passing':>13s}"
          f"{'overlap':>9s}{'best thr':>11s}{'best acc':>10s}")
    y = np.array([r["correct"] for r in rows])
    scored = {}
    for key, label in (("info_total", "dTE * N"),
                       ("effect_size", "dTE * sqrt(N)"),
                       ("effect_sq", "dTE^2 * N"),
                       ("n", "N alone"),
                       ("dte_true", "dTE alone")):
        v = np.array([r[key] for r in rows], dtype=float)
        passing, failing = v[y], v[~y]
        if not len(passing) or not len(failing):
            continue
        # a clean law => every failure below every success (no overlap)
        overlap = int((failing > passing.min()).sum() + (passing < failing.max()).sum())
        # accuracy of the best threshold, not of an arbitrary midpoint
        accs = [((v > t) == y).mean() for t in np.unique(v)]
        thr, acc = float(np.unique(v)[int(np.argmax(accs))]), float(max(accs))
        scored[key] = (label, overlap, acc, thr, float(failing.max()),
                       float(passing.min()))
        print(f"  {label:14s}{failing.max():13.3f}{passing.min():13.3f}"
              f"{overlap:9d}{thr:11.3f}{100*acc:9.1f}%")

    if scored:
        # rank by accuracy, breaking ties toward fewer misordered pairs
        best_key = max(scored, key=lambda k: (scored[k][2], -scored[k][1]))
        label, overlap, acc, thr, mx, mn = scored[best_key]
        n_alone = scored.get("n", (None,) * 6)[2]
        print(f"\n  best separation: {label} "
              f"({overlap} misordered pairs out of {len(rows)} runs, "
              f"{100*acc:.1f}% at {label} > {thr:.3g})")
        if overlap == 0:
            print(f"  => rule: detection succeeds when {label} > ~{mx:.3g}"
                  f"  (no counterexample between {mx:.3g} and {mn:.3g})")
        elif n_alone is not None and best_key != "n" and \
                (acc - n_alone) * len(rows) < 2:
            print(f"  => NO product law in this range: the best composite beats "
                  f"'N alone' ({100*n_alone:.1f}%) by under 2 runs out of "
                  f"{len(rows)}.\n     Detection is limited by sample count "
                  f"(threshold N > {scored['n'][3]:.0f}), not by the "
                  f"coupling-strength product.")
        else:
            print(f"  => approximate rule: {label} > {thr:.3g}, "
                  f"which classifies {100*acc:.0f}% of runs correctly")
    plot(rows, args)


def plot(rows, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tende.viz import INK, INK_MUTED, PALETTE, SURFACE, style

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.0), facecolor=SURFACE, sharey=True)
    # "N alone" is the control panel: if the couplings collapse there too, the
    # composite statistics are not explaining anything the sample count doesn't.
    stats = [("info_total", "dTE × N"), ("effect_size", "dTE × √N"),
             ("effect_sq", "dTE² × N"), ("n", "N alone (control)")]
    couplings = sorted({r["coupling"] for r in rows})

    for ax, (key, label) in zip(axes, stats):
        for i, c in enumerate(couplings):
            sub = [r for r in rows if r["coupling"] == c]
            xs = sorted({r[key] for r in sub})
            ys = [np.mean([r["correct"] for r in sub if r[key] == v]) for v in xs]
            ax.plot(xs, [100 * y for y in ys], "-o", ms=6, lw=1.8,
                    color=PALETTE[i % len(PALETTE)], mec=SURFACE, mew=0.8,
                    label=f"c={c}")
        ax.set_xscale("log")
        ax.set_xlabel(label, color=INK, fontsize=9.5)
        ax.axhline(50, color=INK_MUTED, ls=":", lw=1)
        ax.set_title(label, color=INK, fontsize=11)
        style(ax)
        if key == "n":                       # only 4 distinct values; label them
            ax.set_xticks(sorted({r["n"] for r in rows}))
            ax.set_xticklabels([str(n) for n in sorted({r["n"] for r in rows})],
                               fontsize=8)
            ax.minorticks_off()
    axes[0].set_ylabel("delay recovered (% of seeds)", color=INK, fontsize=9)
    axes[0].set_ylim(-5, 105)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Which quantity governs detection? A true invariant would collapse "
                 "all four couplings onto one curve — none of the composites does, "
                 "but sample count nearly already has",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = args.out / "detection_limit.png"
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()