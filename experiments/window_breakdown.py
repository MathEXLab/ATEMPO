"""How short can the windows get before each method loses the moving lag?

The time-varying benchmark (SUMMARY §4.16c) used 1000-sample windows, where
independent per-window refitting works fine and the time axis is a net cost.
The time axis was built for the regime where refitting FAILS -- §4.14's Santa
Fe bind, where the analysis wanted 500-sample windows that sit below the
detection floor of §4.8. This shrinks the windows until each method breaks.

    ATEMPO   ONE fit on the whole series, evaluated at every window
                     count. Windows share fitting strength; only the
                     expectation is local.
    everything else  one refit PER WINDOW -- the only route available without
                     time conditioning. Cost grows as windows shrink, and each
                     fit sees fewer samples.

System: the delay-2 -> delay-5 switch, so the truth is unambiguous per window.

    python experiments/window_breakdown.py --methods var npeet --windows 8 16 32
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atempo_datasets.lagged import lagged_linear_gaussian_system  # noqa: E402

N, C, BY = 8000, 0.5, 0.4


def build(seed=0, system="switch"):
    """(src, tgt) for a delay that switches 2 -> 5 at the midpoint.

    `switch`     lagged linear Gaussian. VAR's exact model class, so VAR is
                 unbeatable at any window length -- useful as a ceiling, useless
                 as a comparator.
    `switch_sq`  MEAN-BLIND squared coupling, y_t <- (x_{t-m}^2 - 1). The linear
                 correlation at the true lag is ~0, so VAR returns ~0 and cannot
                 rank the lags at all (SUMMARY §4.11). This is the version where
                 the comparison is actually informative.
    """
    if system in ("drift", "null"):
        # the other two time-varying systems, exactly as the 1000-sample-window experiment builds them
        from experiments.timevarying_baselines import make
        src, tgt, _ = make(system, seed)
        return src, tgt
    if system == "switch":
        x1, y1 = lagged_linear_gaussian_system(N // 2, couplings={2: C}, by=BY, seed=seed)
        x2, y2 = lagged_linear_gaussian_system(N // 2, couplings={5: C}, by=BY, seed=seed + 1)
        return np.concatenate([y1, y2]), np.concatenate([x1, x2])

    # `switch_sq`     c = 0.80 -> TE 0.9876  (STRONG; not comparable to the
    #                 linear system, which sits at 0.1276)
    # `switch_sq_wk`  c = 0.1191 -> TE 0.1276  (effect-size MATCHED to the
    #                 linear system, so only linearity differs between them)
    c_sq = 0.80 if system == "switch_sq" else 0.1191
    r = np.random.default_rng(seed)
    burn, tot = 200, N + 200
    x = r.normal(size=tot)
    eps = r.normal(0.0, 0.3, tot)
    y = np.zeros(tot)
    for tt in range(1, tot):
        m = 2 if (tt - burn) < N // 2 else 5
        drive = c_sq * (x[tt - m] ** 2 - 1.0) if tt - m >= 0 else 0.0
        y[tt] = 0.5 * y[tt - 1] + drive + eps[tt]
    return x[burn:], y[burn:]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+",
                   default=["npeet", "mine", "liang", "pcmi", "dtw",
                            "ATEMPO lag only (per-window)"])
    p.add_argument("--windows", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--max-l", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--system", default="switch", choices=["switch", "switch_sq", "switch_sq_wk", "drift", "null"])
    p.add_argument("--timeaxis", action="store_true",
                   help="run the time-conditioned model: ONE fit, all window counts")
    p.add_argument("--fit-once", action="store_true",
                   help="the baselines' OTHER route: fit each method ONCE on the whole "
                        "recording (the same data the time-conditioned model sees) and "
                        "apply its single detected lag to every window")
    p.add_argument("--pooled", action="store_true",
                   help="the ABLATION: the same single fit WITHOUT series_time, "
                        "so the expectation is local but the density is pooled")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/synthetic/windows"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from atempo.metrics import marginal_gains
    src, tgt = build(args.seed, args.system)
    truth = {"null": (lambda c: 3), "drift": (lambda c: int(round(2 + 3 * c / (N - 1))))}.get(
        args.system, lambda c: 2 if c < N // 2 else 5)          # planted lag at the window centre
    rows = []

    if args.pooled or args.timeaxis:
        # ONE fit for every window count -- that is the whole point
        from atempo.data import build_te_windows
        from atempo.estimator import ATEMPO
        Y, X, Z = build_te_windows(src, tgt, k=args.max_k, l=args.max_l)
        t0 = time.time()
        # --pooled is the ABLATION of --timeaxis: identical in every respect
        # except series_time. One fit over the whole record, evaluated per
        # window, but the network is never told WHERE in the record it is --
        # so the expectation is local while the density is pooled.
        _ta = bool(args.timeaxis)
        _name = "ATEMPO" if _ta else "ATEMPO lag only"
        model = ATEMPO(epochs=400, seed=args.seed, series_time=_ta)
        model.fit(Y, X, Z, k=args.max_k, l=args.max_l)
        fit_min = (time.time() - t0) / 60
        print(f"  {_name}: 1 fit in {fit_min:.1f} min, reused for all "
              f"window counts", flush=True)
        for nw in args.windows:
            edges = np.linspace(0, len(Y), nw + 1).astype(int)
            hits, ks = 0, []
            for w in range(nw):
                lo, hi = int(edges[w]), int(edges[w + 1])
                M = np.array([[model.estimate(k=k, l=l, window=(lo, hi))
                               for l in range(1, args.max_l + 1)]
                              for k in range(1, args.max_k + 1)])
                k_hat = int(np.argmax(marginal_gains(M).mean(axis=1))) + 1
                ks.append(k_hat); hits += (k_hat == truth((lo + hi) // 2))
            rows.append(dict(system=args.system, method=_name, n_windows=nw,
                             win_len=len(Y) // nw, correct=hits, total=nw,
                             rate=hits / nw, n_fits=1, minutes=fit_min,
                             detected=";".join(map(str, ks))))
            print(f"  {_name:16s}{nw:3d} windows ({len(Y)//nw:5d} samples) "
                  f"{hits:3d}/{nw:<3d} = {hits/nw:.2f}", flush=True)
    elif args.fit_once:
        # The reviewer's retort to the time axis is "give the baselines the whole
        # record too". This arm does exactly that: ONE detection per method on all
        # N samples, then that single lag is scored against the truth at every
        # window centre, for every window count. A method with no time axis can
        # only ever be right in the windows whose planted lag happens to match
        # its global answer, so on `switch` the ceiling is 0.5.
        from experiments.timevarying_baselines import detect_window
        for meth in args.methods:
            t0 = time.time()
            k_hat, _ = detect_window(meth, src, tgt, args.max_k, args.max_l, args.seed)
            mins = (time.time() - t0) / 60
            name = f"{meth} (fit once)"
            print(f"  {name:28s} global lag {k_hat}  ({mins:.1f} min, 1 fit)", flush=True)
            for nw in args.windows:
                edges = np.linspace(0, len(src), nw + 1).astype(int)
                hits = sum(int(k_hat) == truth((int(lo) + int(hi)) // 2)
                           for lo, hi in zip(edges[:-1], edges[1:]))
                rows.append(dict(system=args.system, method=name, n_windows=nw,
                                 win_len=len(src) // nw, correct=hits, total=nw,
                                 rate=hits / nw, n_fits=1, minutes=mins,
                                 detected=";".join([str(int(k_hat))] * nw)))
                print(f"  {name:28s}{nw:3d} windows ({len(src)//nw:5d} samples) "
                      f"{hits:3d}/{nw:<3d} = {hits/nw:.2f}", flush=True)
            with open(args.out / f"wb{args.tag}.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader(); wr.writerows(rows)
    else:
        from experiments.timevarying_baselines import detect_window
        for meth in args.methods:
            for nw in args.windows:
                edges = np.linspace(0, len(src), nw + 1).astype(int)
                t0, hits, ks = time.time(), 0, []
                for w in range(nw):
                    lo, hi = int(edges[w]), int(edges[w + 1])
                    if hi - lo <= args.max_k + args.max_l + 5:
                        ks.append(0)       # 0 = window too short, never scored
                        continue                       # window too short to window
                    k_hat, _ = detect_window(meth, src[lo:hi], tgt[lo:hi],
                                             args.max_k, args.max_l, args.seed)
                    ks.append(int(k_hat))
                    hits += (k_hat == truth((lo + hi) // 2))
                mins = (time.time() - t0) / 60
                rows.append(dict(system=args.system, method=meth, n_windows=nw,
                                 win_len=len(src) // nw, correct=hits, total=nw,
                                 rate=hits / nw, n_fits=nw, minutes=mins,
                                 detected=";".join(map(str, ks))))
                print(f"  {meth:16s} {nw:3d} windows ({len(src)//nw:5d} samples) "
                      f"{hits:3d}/{nw:<3d} = {hits/nw:.2f}  ({mins:.1f} min, "
                      f"{nw} refits)", flush=True)
                with open(args.out / f"wb{args.tag}.csv", "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    wr.writeheader(); wr.writerows(rows)
    with open(args.out / f"wb{args.tag}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
