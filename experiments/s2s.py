"""S2S climate indices: which lag carries information into US temperature?

Core-10 from the S2S-TS archive: 10 climate indices + 4 US regional targets,
daily 1979-2025. Subseasonal prediction lives at week-1 to week-6 leads, so
the series are resampled to weekly means (the archive's own convention,
`label="left", closed="left"`, i.e. causal) and lag k means k WEEKS.

Why this dataset suits TE better than the physiological one (SS4.14): the
TARGETS have low self-predictability -- weekly AR(6) R^2 is 0.11-0.13 for t2m
and 0.008-0.04 for precipitation -- so conditioning on the target's own past
leaves plenty of residual for a feature to explain. SpO2, at R^2 = 0.9945, left
almost none. And 2436 weekly steps is well above the ~1500 floor of SS4.8.

TWO CONFOUNDS THIS SCRIPT HANDLES EXPLICITLY
--------------------------------------------
trend       Several core-10 series carry strong monotone trends over the
            record: sia_barents_kara_anom -2.49 sd, sm_rz_west_us_anom -2.27,
            pdo -1.59, against t2m warming +0.6. A shared trend manufactures
            apparent information flow in BOTH directions, and the archive's own
            README flags the resulting ~0.55-0.58 cross-correlations as trend
            artefacts. `--detrend` (default on) removes a linear trend from
            every series before estimation.
season      The indices are already anomalies against a day-of-year
            climatology, so the mean annual cycle is gone; residual seasonal
            modulation of VARIANCE is not, and is not corrected here. Treat a
            detected lag near 52 weeks with suspicion.

    python experiments/s2s.py --targets t2m_west_us_anom --max-k 8
    python experiments/s2s.py --all --n-surrogates 19
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CSV = (Path(__file__).resolve().parent.parent
       / "S2S-TS/core10/s2s_core10_daily.csv")
FEATURES = ["nino34", "rmm1", "rmm2", "pdo", "u10_60n", "ao", "epo",
            "sia_barents_kara_anom", "sm_rz_west_us_anom",
            "sm_rz_great_plains_anom"]
TARGETS = ["t2m_west_us_anom", "t2m_east_us_anom",
           "tp_west_us_anom", "tp_east_us_anom"]


def load(freq="7D", detrend=True, start="1979-05-01"):
    """Weekly means, optionally linearly detrended, standardised."""
    import pandas as pd

    df = pd.read_csv(CSV, index_col="time", parse_dates=True).loc[start:]
    if freq:
        df = df.resample(freq, label="left", closed="left").mean()
    df = df.dropna()
    if detrend:
        t = np.arange(len(df), dtype=float)
        for c in df.columns:          # remove the shared warming/drying trend
            b = np.polyfit(t, df[c].values, 1)
            df[c] = df[c].values - np.polyval(b, t)
    return (df - df.mean()) / df.std()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", nargs="+", default=FEATURES)
    p.add_argument("--targets", nargs="+", default=TARGETS)
    p.add_argument("--all", action="store_true", help="every feature x target pair")
    p.add_argument("--freq", default="7D", help="resample rule; '' keeps daily")
    p.add_argument("--no-detrend", action="store_true")
    p.add_argument("--max-k", type=int, default=8, help="lags in weeks")
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--n-surrogates", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=1,
                   help="refit the SIGNAL this many times with different seeds. "
                        "Surrogates give the null (is it above noise); seeds "
                        "give the estimator's own variability (is lead A above "
                        "lead B). Comparing two leads needs seeds, not "
                        "surrogates.")
    p.add_argument("--lead", type=int, default=0,
                   help="forecast LEAD in weeks. Shifts the source back by "
                        "lead-1 so that lag 1 of the shifted series IS the "
                        "lead -- the quantity a forecaster actually has. "
                        "Marginal gain dTE(k) is the WRONG estimand for this: "
                        "it conditions on lags 1..k-1, which for a week-k "
                        "forecast are future source values you do not have.")
    p.add_argument("--shard", default="", help='"i/N" over the pair list')
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=Path("results/s2s"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from tempo import transfer_entropy_profile
    from tempo.metrics import marginal_gains

    df = load(args.freq, detrend=not args.no_detrend)
    n = len(df)
    print(f"{n} steps at freq={args.freq or 'daily'}, "
          f"detrend={not args.no_detrend}; lag k = k x {args.freq or '1 day'}")
    if n < 1500:
        print(f"  ** N={n} is below the ~1500 floor (SUMMARY SS4.8) **")

    pairs = [(f, t) for t in args.targets for f in args.features]
    if args.shard:
        i, tot = (int(v) for v in args.shard.split("/"))
        pairs = pairs[i::tot]
    print(f"{len(pairs)} directed pairs\n")

    rows, t0 = [], time.time()
    csv_path = args.out / f"s2s{args.tag}.csv"
    for f_name, t_name in pairs:
        src, tgt = df[f_name].values, df[t_name].values
        if args.lead > 1:
            # x'_t = x_{t-(lead-1)}  =>  lag 1 of x' equals lag `lead` of x, so
            # TE(k=1) here is the information available at that forecast lead,
            # using ONLY source data old enough to have been observed
            sh = args.lead - 1
            src, tgt = src[:len(src) - sh], tgt[sh:]
        rng = np.random.default_rng(args.seed)
        reps = []
        for sd in range(args.seeds):
            Mi = transfer_entropy_profile(src, tgt, max_k=args.max_k,
                                          max_l=args.max_l, epochs=args.epochs,
                                          seed=args.seed + sd)
            reps.append(marginal_gains(Mi).mean(axis=1))
        dte = np.mean(reps, axis=0)
        M = Mi
        k_hat, peak = int(np.argmax(dte)) + 1, float(dte.max())
        peak_sd = float(np.std([r.max() for r in reps])) if len(reps) > 1 else 0.0

        nulls = []
        for i in range(args.n_surrogates):
            # circular shift of the SOURCE only: TE conditions on the target's
            # own past, so shifting the target changes the estimation problem
            shift = int(rng.integers(args.max_k + 1, n - args.max_k - 1))
            Mn = transfer_entropy_profile(np.roll(src, shift), tgt,
                                          max_k=args.max_k, max_l=args.max_l,
                                          epochs=args.epochs,
                                          seed=args.seed + 100 + i)
            nulls.append(float(marginal_gains(Mn).mean(axis=1).max()))
        null = float(np.mean(nulls)) if nulls else float("nan")
        pval = ((1 + sum(v >= peak for v in nulls)) / (1 + len(nulls))
                if nulls else float("nan"))
        rows.append(dict(feature=f_name, target=t_name, lead=args.lead or 1,
                         k_hat=k_hat,
                         peak_dte=peak, peak_sd=peak_sd,
                         n_seeds=args.seeds, te_max=float(M.max()), null=null,
                         ratio=peak / max(null, 1e-9) if nulls else float("nan"),
                         p_value=pval, n=n, n_surrogates=len(nulls),
                         dte=";".join(f"{v:.5f}" for v in dte)))
        print(f"  lead {args.lead or 1}w  {f_name:22s} -> {t_name:18s} k={k_hat} "
              f"peak {peak:.4f}"
              + (f" +/-{peak_sd:.4f}" if args.seeds > 1 else "")
              + f"  TE {M.max():.4f}"
              + (f"  null {null:.4f}  p={pval:.3f}" if nulls else ""), flush=True)
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    print(f"\ntotal {(time.time()-t0)/60:.0f}m -> {csv_path}")


if __name__ == "__main__":
    main()
