"""Relative forecasting error for the TENDE -> ATEMPO ladder, the paper's protocol exactly
(experiments/tv_forecast_from_lags.py): the detected lag sequence of every arm is applied, window by window, to
INDEPENDENT realisations of the same system (seeds 500 + f), a forecaster with the target's own last 3 values plus the
one detected source lag is chosen on validation and scored on test, and the test MSE is divided by the oracle's (the
planted lag in every window, same realisation).  Nothing is re-detected here; sequences come from readouts.ablation_tv_rows
(the saved surfaces, published-TENDE cells and the paper's own CSVs).

    uv run python experiments/surfaces/tv_forecast.py [phase]    # -> results/surfaces/ablation_tv_forecast[_phase].csv
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.tv_forecast_from_lags import design, fit_score, true_lag          # noqa: E402
from experiments.window_breakdown import build as wb_build, N as WB_N              # noqa: E402
import readouts as RO                                                              # noqa: E402

K, N_FORECAST, OFFSET = 8, 3, 500


def _mse(system, fseed, lags_by_row, arm):
    src, tgt = wb_build(fseed + OFFSET, system)
    blk = WB_N // 2
    X, yy, idx = design(src, tgt, arm, blk, lags_by_row, K)
    f = (idx % blk) / blk
    tr, va, te = f < 0.70, (f >= 0.70) & (f < 0.85), f >= 0.85
    mse, _ = fit_score(X[tr], yy[tr], X[va], yy[va], X[te], yy[te], fseed)
    return float(mse)


def _oracle(args):
    system, fseed = args
    truth = np.array([true_lag(i, WB_N // 2) for i in range(WB_N)])
    return system, fseed, _mse(system, fseed, truth, "oracle_local")


def _cell(args):
    system, fseed, key, detected = args
    lags = [int(v) for v in detected.split(";")]
    nw = len(lags)
    edges = np.linspace(0, WB_N, nw + 1).astype(int)
    lbr = np.ones(WB_N, dtype=int)
    for (lo, hi), kk in zip(zip(edges[:-1], edges[1:]), lags):
        lbr[lo:hi] = kk
    return key, fseed, _mse(system, fseed, lbr, "detected")


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "tv"
    rows = RO.ablation_tv_rows(phase=phase)
    rows = rows[rows.detected.astype(str).str.len() > 0].reset_index(drop=True)
    systems = sorted(rows.system.unique())
    with Pool(min(64, len(rows) * N_FORECAST)) as pool:
        orc = {(s, f): m for s, f, m in pool.map(_oracle, [(s, f) for s in systems for f in range(N_FORECAST)])}
        jobs = [(r.system, f, i, r.detected) for i, r in rows.iterrows() for f in range(N_FORECAST)]
        print(f"{len(rows)} sequences x {N_FORECAST} forecast realisations = {len(jobs)} forecasts", flush=True)
        res = pool.map(_cell, jobs, chunksize=4)
    out = []
    for i, f, mse in res:
        r = rows.loc[i]
        out.append(dict(system=r.system, det_seed=int(r.seed), arm=r.arm, fit=r.fit, win_len=int(r.win_len),
                        n_windows=int(r.n_windows), forecast_seed=f, rate=float(r.rate), mse=mse,
                        oracle=orc[(r.system, f)], ratio=mse / orc[(r.system, f)]))
    df = pd.DataFrame(out)
    # the paper's own per-window 'TENDE' sequences were never saved (pre-patch CSVs), but the paper's forecast CSVs hold
    # their MSEs on the same forecast realisations: take those ratios as published (mse / oracle_local, same seed).
    fdir = ROOT / "results" / "synthetic" / "forecast"
    for fname, method, fit in (("tvf_fl.csv", "TENDE", "per window"), ("tvf_fl_fo_tende.csv", "TENDE (fit once)", "once")):
        f = fdir / fname
        if not f.exists():
            continue
        pf = pd.read_csv(f)
        orc_p = pf[pf.method == "oracle_local"].set_index(["system", "seed"]).mse
        q = pf[(pf.method == method) & (pf.n_windows > 0) & pf.system.isin(systems)]
        have = set(zip(df[df.arm.str.contains("paper")].fit, df[df.arm.str.contains("paper")].win_len))
        for _, r in q.iterrows():
            if (fit, int(WB_N // r.n_windows)) in have:
                continue                      # computed above from a saved sequence
            o = float(orc_p.loc[(r.system, r.seed)])
            out.append(dict(system=r.system, det_seed=0, arm="per-cell sub-grid ATEMPO (paper 'TENDE')", fit=fit,
                            win_len=int(WB_N // r.n_windows), n_windows=int(r.n_windows), forecast_seed=int(r.seed),
                            rate=float(r.detect_rate), mse=float(r.mse), oracle=o, ratio=float(r.mse) / o))
    df = pd.DataFrame(out)
    df.to_csv(RO.R / ("ablation_tv_forecast.csv" if phase == "tv" else f"ablation_tv_forecast_{phase}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(df.groupby(["fit", "arm", "win_len"]).ratio.mean().unstack("win_len").round(2))
    # sanity: the paper's oracle MSEs for the same forecast realisations
    paper = ROOT / "results" / "synthetic" / "forecast" / "tvf_fl.csv"
    if paper.exists():
        pf = pd.read_csv(paper); pf = pf[pf.method == "oracle_local"]
        print("oracle MSE here vs paper csv:")
        for (s, f), m in sorted(orc.items()):
            q = pf[(pf.system == s) & (pf.seed == f)]
            print(f"  {s:13s} f{f}  {m:.4f}  paper {float(q.mse.iloc[0]) if len(q) else float('nan'):.4f}")


if __name__ == "__main__":
    main()
