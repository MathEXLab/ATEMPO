"""Score the future-year lag sets (train / future_model / future_fresh) on 2023 with the paper's ridge, with the
references of w5k_seasonal_sets.py, and give the noise-floor comparisons: Jaccard between two training-year fits
(te_h128 vs te_h256 pooled sets) and smoothed-profile (rolling median, w=25) correlations per pair."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "experiments"))
from w5k_core import HORIZON, VARS, amortized_profile, load_split, pick, rolling_median
from w5k_rescore_mse import SIGMA, score_many_mse
OUT = ROOT / "results/w5k_future"
sets = {k: list(v) for k, v in json.load(open(OUT / "sets.json")).items()}
seas = json.load(open(ROOT / "results/w5k_seasonal/sets.json"))
sets["recent48"] = list(range(1, 49))
sets["atempo48_paper_h128"] = [1,2,3,4,6,7,11,14,15,18,23,24,27,29,34,35,46,48,60,67,71,72,96,116,120,136,141,144,153,167,175,192,207,208,216,254,258,306,327,328,329,330,331,332,333,334,335,336]
sets["random48"] = [7,9,11,21,27,40,43,44,67,75,78,83,87,93,94,97,104,124,125,127,131,137,143,146,149,163,165,166,168,169,197,220,234,243,248,250,256,260,261,268,278,281,294,314,316,319,330,335]
J = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))
print("Jaccard, two training-year fits (h128 paper set vs h256 pooled set): %.2f" % J(sets["atempo48_paper_h128"], sets["train"]))
print("Jaccard train vs future_model %.2f | train vs future_fresh %.2f | future_model vs future_fresh %.2f" % (
    J(sets["train"], sets["future_model"]), J(sets["train"], sets["future_fresh"]), J(sets["future_model"], sets["future_fresh"])))
rows = []
for f in sorted(glob.glob(str(OUT / "future_*_to_*.npz"))):
    z = np.load(f); g = {k: rolling_median(np.clip(np.diff(z[k], prepend=0.0), 0, None), 25) for k in ("train", "future_model", "future_fresh")}
    rows.append(dict(pair=Path(f).stem[7:], sm_rho_train_fm=spearmanr(g["train"], g["future_model"])[0],
                     sm_rho_train_ff=spearmanr(g["train"], g["future_fresh"])[0], sm_rho_fm_ff=spearmanr(g["future_model"], g["future_fresh"])[0]))
sm = pd.DataFrame(rows); print("\nsmoothed-profile Spearman (median over pairs): train~future_model %.2f  train~future_fresh %.2f  future_model~future_fresh %.2f" % tuple(sm.iloc[:, 1:].median()))
sm.to_csv(OUT / "smoothed_rho.csv", index=False)
ctx = load_split(ROOT / "results/weather5k/stations_300.npz", pred=168, verbose=False)
mae, mse, lams = score_many_mse(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"], ctx["V"], ctx["Bv"], ctx["yvar"], ctx["rows"], 168, sets)
tab = pd.DataFrame({k: dict(MSE_norm=float(np.mean(mse[k] / SIGMA ** 2)), lam=lams[k]) for k in sets}).T
tab["d_vs_recent_%"] = 100 * (tab.MSE_norm / tab.loc["recent48", "MSE_norm"] - 1)
tab["d_vs_train_%"] = 100 * (tab.MSE_norm / tab.loc["train", "MSE_norm"] - 1)
order = ["recent48", "random48", "atempo48_paper_h128", "train", "future_model", "future_fresh"]
print("\nridge on the 2023 test year, 300 stations, normalised MSE"); print(tab.loc[order].round(4).to_string())
tab.loc[order].to_csv(OUT / "ridge_2023.csv")

# ---- the same sets by calendar quarter of the forecast origin (the layout of results/w5k_seasonal/table.csv) ----
EDGES_DOY = [0, 91, 182, 273, 366]
doy = np.load(ROOT / "results/weather5k/stations_300.npz")["time"][:, 1]
rows_ = ctx["rows"]; season = np.digitize(doy[rows_], EDGES_DOY[1:-1])
recs = []
for q in range(4):
    rq = rows_[season == q]
    _, mse_q, _ = score_many_mse(ctx["X"], ctx["mu"], ctx["sd"], ctx["A"], ctx["B"], ctx["V"], ctx["Bv"], ctx["yvar"], rq, 168, sets)
    recs += [dict(quarter=q, n_rows=len(rq), set=k, MSE_norm=float(np.mean(mse_q[k] / SIGMA ** 2))) for k in sets]
dq = pd.DataFrame(recs)
piv = dq.pivot_table(index="set", columns="quarter", values="MSE_norm")
w = dq.groupby("quarter").n_rows.first()
piv["overall"] = (piv[[0, 1, 2, 3]] * w.values).sum(1) / w.sum()
piv["d_vs_recent_%"] = 100 * (piv.overall / piv.loc["recent48", "overall"] - 1)
piv["d_vs_pooled_%"] = 100 * (piv.overall / piv.loc["train", "overall"] - 1)
print("\nby calendar quarter of the forecast origin"); print(piv.loc[order].round(4).to_string())
piv.loc[order].to_csv(OUT / "ridge_2023_quarters.csv")
