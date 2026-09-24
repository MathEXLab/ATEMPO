"""Which of ATEMPO's selected lags do the forecasting work? Ridge ablation by band.

The iTransformer arms (w5k_itrans_arm.sh) use ATEMPO's RAW top-n lags, and at
n = 24 six of them sit in the last seven hours of the 336-lag axis -- the
boundary band where the amortised profile carries its ramp artefact. Either
those lags carry information at ~14 days, or ATEMPO wins the forecast with 18
useful lags against 24 for every other selector. This settles it with the
paper's ridge protocol (w5k_core: standardised lambda criterion, 300 stations,
test 2023), for every band the set contains:

  full     the selected set as used
  drop     the set without the band (a smaller budget)
  refill   the band replaced by the next-ranked lags outside it, same budget
  random   the band replaced by random lags outside the set, same budget,
           --n-random draws (mean / SD in the notebook)
  loo      leave-one-out: the set without each single lag, so every lag gets
           its own marginal value and a band's worth can be stated per lag

plus the benchmark's contiguous set at the same budget and at 48, so every row
can be read as a delta against recent@48 like the paper's other tables. Scored
in MAE and MSE in one pass (w5k_rescore_mse.score_many_mse), with the
benchmark-normalised MSE (mean over variables of MSE_v / sigma_v^2) that
Table 1 reports.

    python experiments/w5k_band_ablation.py            -> results/weather5k/ridge/band_ablation.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.w5k_core import (VARS, HORIZON, BANDS, band_of, amortized_profile,  # noqa: E402
                                  to_axis, pick, load_split)
from experiments.w5k_rescore_mse import score_many_mse, SIGMA  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("results/weather5k/stations_300.npz"))
    p.add_argument("--te-dir", default="results/weather5k/te_h128")
    p.add_argument("--budgets", type=int, nargs="+", default=[24, 48])
    p.add_argument("--pred-len", type=int, default=168)
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/weather5k/ridge"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    vals, grid, npair = amortized_profile(a.te_dir)
    score = to_axis(vals, grid)
    order = [int(l) for l in np.argsort(score)[::-1] + 1 if np.isfinite(score[l - 1])]
    print(f"ATEMPO profile from {npair} pairs ({a.te_dir})")

    # the sets the iTransformer arms were trained on, to confirm we ablate the same lags
    sh = Path(__file__).with_name("w5k_itrans_arm.sh")
    arms = {int(m.group(1)): sorted(int(x) for x in m.group(2).split())
            for m in re.finditer(r'^ATEMPO(\d+)="([\d ]+)"', sh.read_text(), re.M)} if sh.exists() else {}

    sets, meta = {}, {}

    def add(key, lags, **kw):
        sets[key] = sorted(lags)
        meta[key] = dict(lags=" ".join(map(str, sorted(lags))), n_lags=len(lags), **kw)

    add("reference|48", list(range(1, 49)), budget=48, band="", variant="recent@48", draw=-1)
    for nb in a.budgets:
        full = pick(score, nb)
        if nb in arms and arms[nb] != full:
            print(f"  WARNING budget {nb}: profile top-{nb} differs from w5k_itrans_arm.sh")
        add(f"recent|{nb}", list(range(1, nb + 1)), budget=nb, band="", variant=f"recent@{nb}", draw=-1)
        add(f"full|{nb}", full, budget=nb, band="", variant="full", draw=-1)
        comp = {b: sum(band_of(l) == b for l in full) for b in BANDS}
        print(f"  budget {nb}: " + ", ".join(f"{b} {n}" for b, n in comp.items() if n))
        for l in full:
            add(f"loo|{nb}|{l}", [x for x in full if x != l], budget=nb, band=band_of(l), variant="loo", draw=l)
        for b in BANDS:
            keep = [l for l in full if band_of(l) != b]
            k = nb - len(keep)
            if k == 0:
                continue
            add(f"drop|{nb}|{b}", keep, budget=nb, band=b, variant="drop", draw=-1)
            nxt = [l for l in order if l not in full and band_of(l) != b][:k]
            add(f"refill|{nb}|{b}", keep + nxt, budget=nb, band=b, variant="refill", draw=-1)
            pool = np.array([l for l in range(1, HORIZON + 1) if l not in full and band_of(l) != b])
            for d in range(a.n_random):
                add(f"random|{nb}|{b}|{d}", keep + rng.choice(pool, k, replace=False).tolist(),
                    budget=nb, band=b, variant="random", draw=d)

    ctx = load_split(a.npz, a.pred_len)
    print(f"\nscoring {len(sets)} lag sets in one station pass", flush=True)
    mae, mse, lams = score_many_mse(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"],
                                    ctx["V"], ctx["Bv"], ctx["yvar"], ctx["rows"], a.pred_len, sets)
    df = pd.DataFrame([dict(key=k, **meta[k], lam=lams[k],
                            **{f"MAE_{v}": mae[k][i] for i, v in enumerate(VARS)},
                            **{f"MSE_{v}": mse[k][i] for i, v in enumerate(VARS)},
                            MSE_norm=float(np.mean(mse[k] / SIGMA ** 2))) for k in sets])
    df.to_csv(a.out / "band_ablation.csv", index=False)
    ref = df[df.key == "reference|48"].iloc[0]
    df["dMAE"] = [np.mean([(r[f"MAE_{v}"] - ref[f"MAE_{v}"]) / ref[f"MAE_{v}"] * 100 for v in VARS])
                  for _, r in df.iterrows()]
    df["dMSE"] = 100 * (df.MSE_norm / ref.MSE_norm - 1)
    summ = df[df.variant != "random"].set_index("key")[["dMAE", "dMSE"]].round(2)
    rnd = df[df.variant == "random"].groupby(["budget", "band"])[["dMAE", "dMSE"]].agg(["mean", "std"]).round(2)
    print("\ndelta vs recent@48 (%): MAE mean over the five variables, benchmark-normalised MSE")
    print(summ.to_string()); print("\nrandom refill:"); print(rnd.to_string())
    print(f"\n-> {a.out}/band_ablation.csv ({len(df)} lag sets)")


if __name__ == "__main__":
    main()
