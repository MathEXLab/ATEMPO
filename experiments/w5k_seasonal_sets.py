"""Comment 2 (weather): season-specific ATEMPO lag sets, selected on the training years, scored on
the held-out test year (2023) with the paper's ridge, per calendar quarter.

Sets come from results/weather5k/te_h256 (the fits whose per-quarter profiles are saved): the pooled
profile (global column at l = 24, per-pair normalised, as w5k_core.amortized_profile) and the four
quarterly profiles (seasonal_k), each -> top-48 by w5k_core.pick. References: recent 48 h, the paper's
ATEMPO48 (from te_h128), the paper's random 48. The ridge penalty is chosen on 2022 per set, as in
the paper. Writes sets.json (consumed by the patched loader via W5K_LAG_SET_SEASONAL) and scores.csv.

    uv run python experiments/w5k_seasonal_sets.py
"""
import glob, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from w5k_core import HORIZON, NV, VARS, band_of, load_split, pick      # noqa: E402
from w5k_rescore_mse import SIGMA, score_many_mse                        # noqa: E402

OUT = ROOT / "results/w5k_seasonal"; OUT.mkdir(parents=True, exist_ok=True)
TE = ROOT / "results/weather5k/te_h256"
NPZ = ROOT / "results/weather5k/stations_300.npz"
EDGES_DOY = [0, 91, 182, 273, 366]              # calendar quarters by day of year
ATEMPO48_PAPER = [1,2,3,4,6,7,11,14,15,18,23,24,27,29,34,35,46,48,60,67,71,72,96,116,120,136,141,144,153,167,175,192,207,208,216,254,258,306,327,328,329,330,331,332,333,334,335,336]
RANDOM48 = [7,9,11,21,27,40,43,44,67,75,78,83,87,93,94,97,104,124,125,127,131,137,143,146,149,163,165,166,168,169,197,220,234,243,248,250,256,260,261,268,278,281,294,314,316,319,330,335]

files = sorted(glob.glob(str(TE / "te_*_to_*.npz")))
def prof(getter):
    tot, n = np.zeros(HORIZON), 0
    for f in files:
        z = np.load(f); g = np.clip(np.diff(getter(z), prepend=0.0), 0, None)
        if g.sum() > 0: tot += g / g.sum(); n += 1
    return tot / n
pooled = prof(lambda z: z["global_kl"][:HORIZON, 3])
seasons = [prof(lambda z, q=q: z["seasonal_k"][q, :HORIZON]) for q in range(4)]
sets = {"recent48": list(range(1, 49)), "random48": RANDOM48, "atempo48_paper": ATEMPO48_PAPER,
        "pooled48": pick(pooled, 48)}
for q in range(4):
    sets[f"Q{q}_48"] = pick(seasons[q], 48)
json.dump(dict(edges_doy=EDGES_DOY, sets=[sets[f"Q{q}_48"] for q in range(4)], pooled=sets["pooled48"],
               source=str(TE), rule="w5k_core.pick top-48 of the per-pair-normalised clipped gain profile"),
          open(OUT / "sets.json", "w"), indent=1)
for k, v in sets.items():
    print(f"{k:15s} bands {dict(sorted(pd.Series([band_of(l) for l in v]).value_counts().items()))}")

t0 = time.time()
ctx = load_split(NPZ, pred=168)
doy = np.load(NPZ)["time"][:, 1]
rows = ctx["rows"]; season = np.digitize(doy[rows], EDGES_DOY[1:-1])
print(f"split loaded in {time.time()-t0:.0f}s; test rows per quarter {np.bincount(season).tolist()}", flush=True)

recs = []
for q in range(4):
    rq = rows[season == q]
    mae, mse, lams = score_many_mse(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"], ctx["V"], ctx["Bv"],
                                    ctx["yvar"], rq, 168, sets)
    for name in sets:
        recs.append(dict(quarter=q, n_rows=len(rq), set=name, lam=lams[name],
                         **{f"MSE_{v}": mse[name][i] for i, v in enumerate(VARS)},
                         **{f"MAE_{v}": mae[name][i] for i, v in enumerate(VARS)},
                         MSE_norm=float(np.mean(mse[name] / SIGMA ** 2))))
df = pd.DataFrame(recs)
# the seasonal arm: quarter q scored with its own set
seas = df[df.apply(lambda r: r["set"] == f"Q{r.quarter}_48", axis=1)].copy(); seas["set"] = "seasonal48"
df = pd.concat([df, seas], ignore_index=True)
df.to_csv(OUT / "scores.csv", index=False)
piv = df.pivot_table(index="set", columns="quarter", values="MSE_norm")
w = df.groupby("quarter").n_rows.first()
piv["overall"] = (piv[[0, 1, 2, 3]] * w.values).sum(1) / w.sum()
ref = piv.loc["recent48", "overall"]; pl = piv.loc["pooled48", "overall"]
piv["d_vs_recent_%"] = 100 * (piv.overall / ref - 1); piv["d_vs_pooled_%"] = 100 * (piv.overall / pl - 1)
order = ["recent48", "random48", "atempo48_paper", "pooled48", "Q0_48", "Q1_48", "Q2_48", "Q3_48", "seasonal48"]
print("\nnormalised MSE (ridge, 300 stations, test year 2023) by calendar quarter of the forecast origin")
print(piv.loc[order].round(4).to_string())
piv.loc[order].to_csv(OUT / "table.csv")
