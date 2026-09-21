"""Template: run TENDE on YOUR data, with the null calibration it needs.

Point this at two aligned time series and it reports which source lag carries
information about the target, calibrated against a surrogate null. It is meant
to be copied and edited, not imported.

    python experiments/run_on_your_data.py --npz mydata.npz --src x --tgt y
    python experiments/run_on_your_data.py --csv mydata.csv --src price --tgt demand

Input: any two arrays of equal length, 1-D or (T, d). They must be sampled on
the same clock, with row t of each meaning "time t".

WHAT THIS DOES, AND WHY EACH STEP IS THERE
------------------------------------------
1. Fits ONE amortized model and reads TE(k, l) off it for every lag pair.
2. Takes the marginal gain dTE(k) = TE(k) - TE(k-1) and its argmax as the
   detected lag. Gains, not levels: TE(k) is non-decreasing in k, so the level
   keeps rising after the causal lag and its argmax is meaningless.
3. Refits on circularly-shifted copies of the source to build a NULL. This is
   not optional. In-sample estimation on short series manufactures TE on
   provably independent data, so a raw TE of 0.15 nats may be pure floor. The
   only interpretable statement is "TE relative to the null for THIS pair at
   THIS length".

READ THE CHECKLIST BELOW BEFORE TRUSTING THE OUTPUT.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CHECKLIST = """
BEFORE YOU TRUST THE NUMBER
---------------------------
length      Detection needs roughly N >= 1500 samples for an effect of the
            size seen in our benchmarks. Below ~500 it fails regardless of how
            strong the coupling is: the binding constraint is fitting the score
            network, not the information in the window. There is no
            coupling x length trade-off that buys you a shorter series.

max_k       Must exceed the delay you are looking for, or the answer cannot be
            represented. If the detected lag lands on max_k, raise it and re-run
            -- that is the estimator's way of saying "off the end of the grid".

dimension   Source features scale as max_k x d. Detection degrades sharply as
            that grows: on our text benchmark, recovery went 1.00 -> 0.75 ->
            0.33 as the embedding went 4 -> 8 -> 16 dims, because the null
            floor rises faster than the signal. Reduce d before raising it.
            A DOWNSTREAM model can use far more dimensions than the estimator
            can -- do not assume one choice suits both.

discrete    This estimator assumes continuous densities. Quantised or count
            data breaks it. Add small dither (--dither) and report that you did.

null        Compare against the surrogate null this script computes, never
            against zero. If your TE does not clear the null band, you have not
            found anything.

direction   TE(X->Y) vs TE(Y->X) is NOT a reliable direction test when the two
            series differ in marginals or self-predictability: they sit on
            different floors and the comparison measures the floors. If you can
            SHIFT one series by a known amount, use atempo.metrics.
            shift_equivariance instead -- whichever direction's detected lag
            tracks the shift is the one the shift acts on.

epochs      Under-training silently inverts results. On our text benchmark a
            60-epoch run ranked the null ABOVE the true signal; at 400 the
            ordering was correct and decisive. Do not economise here.
"""


def load(args):
    if args.npz:
        d = np.load(args.npz)
        return np.asarray(d[args.src], float), np.asarray(d[args.tgt], float)
    if args.csv:
        import csv as _csv
        with open(args.csv) as f:
            rows = list(_csv.DictReader(f))
        return (np.array([float(r[args.src]) for r in rows]),
                np.array([float(r[args.tgt]) for r in rows]))
    raise SystemExit("give --npz or --csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz"), p.add_argument("--csv")
    p.add_argument("--src", required=True, help="column/key of the SOURCE series")
    p.add_argument("--tgt", required=True, help="column/key of the TARGET series")
    p.add_argument("--max-k", type=int, default=10, help="source lags to scan")
    p.add_argument("--max-l", type=int, default=3, help="target lags conditioned on")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--n-surrogates", type=int, default=19,
                   help="null refits; p can never go below 1/(1+n)")
    p.add_argument("--dither", type=float, default=0.0,
                   help="sd of noise added to a quantised target")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/your_data"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from atempo import transfer_entropy_profile
    from atempo.metrics import detect_lags, marginal_gains

    src, tgt = load(args)
    if len(src) != len(tgt):
        raise SystemExit(f"series differ in length: {len(src)} vs {len(tgt)}")
    rng = np.random.default_rng(args.seed)
    if args.dither:
        tgt = tgt + rng.normal(0.0, args.dither, np.shape(tgt))

    n = len(tgt)
    print(f"source {np.shape(src)}  target {np.shape(tgt)}  N = {n}")
    if n < 1500:
        print(f"  ** WARNING: N = {n} is below the ~1500 needed for reliable "
              f"detection (see the checklist). Treat the result as indicative.")
    if len(np.unique(tgt)) < 20 and not args.dither:
        print(f"  ** WARNING: the target takes only {len(np.unique(tgt))} distinct "
              f"values. This estimator assumes continuous densities -- "
              f"consider --dither.")

    print("\nfitting the real pair ...", flush=True)
    M = transfer_entropy_profile(src, tgt, max_k=args.max_k, max_l=args.max_l,
                                 epochs=args.epochs, seed=args.seed)
    dte = marginal_gains(M).mean(axis=1)
    k_hat = int(np.argmax(dte)) + 1

    print(f"fitting {args.n_surrogates} surrogates for the null ...", flush=True)
    null_peaks = []
    for i in range(args.n_surrogates):
        shift = int(rng.integers(args.max_k + 1, n - args.max_k - 1))
        # circular shift breaks the source->target relationship while leaving
        # BOTH series' own marginals and autocorrelation untouched. Shift the
        # SOURCE, never the target: TE conditions on the target's own past, so
        # disturbing the target changes the estimation problem itself.
        s_null = np.roll(np.asarray(src), shift, axis=0)
        Mn = transfer_entropy_profile(s_null, tgt, max_k=args.max_k,
                                      max_l=args.max_l, epochs=args.epochs,
                                      seed=args.seed + 100 + i)
        null_peaks.append(float(marginal_gains(Mn).mean(axis=1).max()))
        print(f"  surrogate {i+1}/{args.n_surrogates}: "
              f"peak dTE {null_peaks[-1]:.4f}", flush=True)

    null = np.array(null_peaks)
    peak = float(dte[k_hat - 1])
    p_val = (1 + int((null >= peak).sum())) / (1 + len(null))

    print("\n" + "=" * 62)
    print(f"  detected lag        k = {k_hat}"
          + ("   ** equals max_k: raise --max-k and re-run **"
             if k_hat == args.max_k else ""))
    print(f"  peak marginal gain      {peak:.4f} nats")
    print(f"  surrogate null          {null.mean():.4f} +/- {null.std():.4f} "
          f"(max {null.max():.4f})")
    print(f"  ratio to null           {peak / max(null.mean(), 1e-9):.2f}x")
    print(f"  p-value                 {p_val:.3f}"
          f"   (floor is {1/(1+len(null)):.3f} with {len(null)} surrogates)")
    print(f"  detected lag SET        {detect_lags(M) or 'none'}")
    print("=" * 62)
    floor = 1 / (1 + len(null))
    if p_val <= 0.05:
        pass
    elif np.isclose(p_val, floor) and floor > 0.05:
        # p can never drop below 1/(1+n_surrogates); with too few surrogates a
        # decisive result is indistinguishable from a null one. Say which it is.
        need = int(np.ceil(1 / 0.05)) - 1
        print(f"  p is AT ITS FLOOR ({floor:.3f}) -- no surrogate matched the "
              f"signal, so this is\n  as strong as {len(null)} surrogates can "
              f"show, NOT evidence of absence. Re-run with\n  "
              f"--n-surrogates {need} to make p <= 0.05 reachable at all.")
    else:
        print("  NOT significant against the null: no lag structure found.")
    print(f"\n  full dTE(k): {np.round(dte, 4).tolist()}")
    np.savez(args.out / "result.npz", M=M, dte=dte, null=null,
             k_hat=k_hat, p_value=p_val)
    print(f"  wrote {args.out / 'result.npz'}")
    print(CHECKLIST)


if __name__ == "__main__":
    main()
