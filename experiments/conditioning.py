"""Does the l-dimension of the TE matrix tell a forecaster how much of the
target's OWN past to use?

`l` is the one axis of TE(k, l) that nothing downstream currently reads --
every forecasting arm in this repo hardcodes its own-lag depth. But the
analytic surface has structure there: TE(k, l) RISES in l until l reaches the
target's own memory order, then is flat to four decimals. Under-conditioning
leaves the target's unexplained variance in the residual, which masks the
source's contribution; once l covers the target's memory, more history adds
nothing. The knee therefore locates the memory depth.

If that is real and estimable, it is directly actionable: the knee is the
number of own lags a forecaster should use. Arms:

    L = l_hat    the knee of the ESTIMATED TE(k, l) profile  (ours)
    L = 1        the naive default
    L = max      use everything (the kitchen sink again)
    L = p        the true AR order (oracle)
    L = BIC      AR order chosen by BIC -- the practitioner's method, and on
                 linear-Gaussian data a strong one

Source lags are held FIXED at the true delay across all arms, so the only
thing varying is own-history depth.

    python experiments/conditioning.py --detect  --out results/conditioning
    python experiments/conditioning.py --forecast --out results/conditioning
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

SYSTEMS = [n for n in REGISTRY if n.startswith("lag_tgtmem_")]
TRUE_P = {"lag_tgtmem_p1": 1, "lag_tgtmem_p3": 3, "lag_tgtmem_p5": 5}


def knee(profile, tau=0.02):
    """Smallest l whose TE is within tau (relative) of the plateau value.

    Defined against the plateau rather than by differencing: the last rising
    step can be smaller than the tolerance while the level is still short of
    saturation, which puts a difference-based knee one lag too late.
    """
    prof = np.asarray(profile, float)
    top = prof[-1]
    if top <= 0:
        return 1
    within = np.flatnonzero((top - prof) / abs(top) < tau)
    return int(within[0]) + 1 if len(within) else len(prof)


def bic_ar_order(y, max_p):
    """AR order of the target by BIC -- the standard baseline for this."""
    y = np.asarray(y, float)
    n = len(y)
    best = (np.inf, 1)
    for p in range(1, max_p + 1):
        X = np.column_stack([np.ones(n - max_p)]
                            + [y[max_p - j:n - j] for j in range(1, p + 1)])
        b, *_ = np.linalg.lstsq(X, y[max_p:], rcond=None)
        r = y[max_p:] - X @ b
        v = float(r @ r / len(r))
        score = len(r) * np.log(v) + np.log(len(r)) * (p + 1)
        if score < best[0]:
            best = (score, p)
    return best[1]


def detect(args) -> None:
    from tende import transfer_entropy_profile

    for name in args.systems:
        path = args.out / f"prof_{name}.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        for seed in range(args.seeds):
            if str(seed) in cache and not args.overwrite:
                print(f"  {name}|{seed}: cached"); continue
            src, tgt, _, _ = get_system(name, args.n_train + args.test_size, seed)
            t0 = time.time()
            M = transfer_entropy_profile(np.asarray(src).ravel()[:args.n_train],
                                         np.asarray(tgt).ravel()[:args.n_train],
                                         max_k=args.max_k, max_l=args.max_l,
                                         epochs=args.epochs, seed=seed)
            prof = M[args.max_k - 1].tolist()          # TE(k=max_k, l=1..L)
            cache[str(seed)] = dict(M=M.tolist(), l_profile=prof,
                                    l_hat=knee(prof, args.tau),
                                    minutes=(time.time() - t0) / 60)
            path.write_text(json.dumps(cache))
            print(f"  {name}|{seed}: l_hat={cache[str(seed)]['l_hat']} "
                  f"(true p={TRUE_P.get(name,'?')})  profile "
                  f"{np.round(prof,4).tolist()}  ({cache[str(seed)]['minutes']:.1f}m)",
                  flush=True)


def forecast(args) -> None:
    import csv

    from sklearn.linear_model import Ridge

    alphas = np.logspace(-4, 4, 17)
    rows = []
    for name in args.systems:
        path = args.out / f"prof_{name}.json"
        if not path.exists():
            print(f"  no profile cache for {name}"); continue
        cache = json.loads(path.read_text())
        p_true = TRUE_P[name]
        src_lag = REGISTRY[name].true_lags[0]
        for seed in range(args.seeds):
            if str(seed) not in cache:
                continue
            src, tgt, _, _ = get_system(name, args.n_train + args.test_size, seed)
            s, t = np.asarray(src).ravel(), np.asarray(tgt).ravel()
            n_in = args.n_train - int(0.2 * args.n_train)

            def mse_at(L):
                """Forecast tgt from L of its own lags plus the source at the
                true delay; penalty tuned on a validation split."""
                m = max(args.max_l, src_lag)
                T = len(t)
                y = t[m:T]
                Z = np.column_stack([t[m - j:T - j] for j in range(1, L + 1)]
                                    + [s[m - src_lag:T - src_lag]])
                Xtr, ytr = Z[:n_in], y[:n_in]
                Xva, yva = Z[n_in:args.n_train], y[n_in:args.n_train]
                Xte, yte = Z[args.n_train:], y[args.n_train:]
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
                best = (np.inf, alphas[0])
                for a in alphas:
                    mdl = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
                    v = float(np.mean((mdl.predict((Xva - mu) / sd) - yva) ** 2))
                    if v < best[0]:
                        best = (v, a)
                mdl = Ridge(alpha=best[1]).fit((Xtr - mu) / sd, ytr)
                return float(np.mean((mdl.predict((Xte - mu) / sd) - yte) ** 2))

            l_hat = cache[str(seed)]["l_hat"]
            l_bic = bic_ar_order(t[:args.n_train], args.max_l)
            curve = {L: mse_at(L) for L in range(1, args.max_l + 1)}
            best_L = min(curve, key=curve.get)
            arms = {"tende": l_hat, "naive_1": 1, "max": args.max_l,
                    "oracle_p": p_true, "bic": l_bic}
            ref = curve[best_L]
            for arm, L in arms.items():
                rows.append(dict(system=name, seed=seed, arm=arm, L=L,
                                 true_p=p_true, mse=curve[L],
                                 excess_pct=100 * (curve[L] - ref) / ref,
                                 best_L=best_L, l_hat=l_hat, l_bic=l_bic))
            print(f"  {name}|{seed}: l_hat={l_hat} bic={l_bic} true={p_true} "
                  f"best_L={best_L}  mse@l_hat={curve[l_hat]:.5f} "
                  f"best={ref:.5f}", flush=True)

    out = args.out / "conditioning.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")
    analyse(rows, args)


def analyse(rows, args):
    import collections
    ARMS = ["tende", "bic", "oracle_p", "naive_1", "max"]
    print("\n=== own-history depth chosen, and what it costs ===")
    print("excess MSE = % above the best achievable depth for that run\n")
    print(f"  {'system':18s}{'true p':>7s}" + "".join(f"{a:>22s}" for a in ARMS))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["system"], r["arm"])].append(r)
    for s in args.systems:
        cells = ""
        for a in ARMS:
            g = by.get((s, a), [])
            if not g:
                cells += f"{'-':>22s}"; continue
            L = np.mean([r["L"] for r in g])
            ex = np.mean([r["excess_pct"] for r in g])
            cells += f"{f'L={L:.1f}  +{ex:.2f}%':>22s}"
        print(f"  {s:18s}{TRUE_P[s]:7d}{cells}")

    print("\n  depth recovery (fraction of runs choosing exactly the true p):")
    for a in ("tende", "bic"):
        hit = np.mean([r["L"] == r["true_p"] for r in rows if r["arm"] == a])
        print(f"    {a:8s} {100*hit:3.0f}%")
    print("\n  Note: on linear-Gaussian data BIC is the right model class and")
    print("  should do well. These systems are a calibration check, not a")
    print("  demonstration -- the point is that the l-axis carries the answer")
    print("  and can be read off the SAME fit that gives the lag and direction.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=SYSTEMS)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=8)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--detect", action="store_true")
    p.add_argument("--forecast", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/conditioning"))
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
