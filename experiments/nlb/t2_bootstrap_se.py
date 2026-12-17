"""Block-bootstrap standard errors for the held-out R^2 cells of T2_extended's four real lag-selection columns.

For every method's B = 5 selection (and the base and all-lags references) the ridge is fitted once, exactly as in
the evaluation, and the held-out R^2 is then bootstrapped over blocks that respect the data's structure: moving
1 s blocks of the contiguous test tail (reaching), the official 600 ms validation chunks (both MC_RTT tasks), and
held-out trials (MC_Maze). 2000 replicates; se = std of the replicate R^2 (per-dimension R^2 averaged over vx, vy,
recomputed per replicate).

    uv run python experiments/nlb/t2_bootstrap_se.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))

NBOOT = 2000
rng = np.random.default_rng(0)


def boot_all(y, preds, groups, nboot=NBOOT):
    """Bootstrap all methods on the SAME resamples: per-method se and paired se of (method - atempo)."""
    uniq = np.unique(groups)
    idx_of = {g: np.flatnonzero(groups == g) for g in uniq}
    names = list(preds)
    reps = {n: np.empty(nboot) for n in names}
    for b in range(nboot):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        i = np.concatenate([idx_of[g] for g in take])
        yy = y[i]; denom = ((yy - yy.mean(0)) ** 2).sum(0)
        for n in names:
            reps[n][b] = float(np.mean(1 - ((yy - preds[n][i]) ** 2).sum(0) / denom))
    se = {n: float(np.std(reps[n])) for n in names}
    dse = {n: float(np.std(reps[n] - reps["atempo"])) for n in names if n != "atempo"}
    return se, dse


def moving_blocks(n, blen):
    g = np.arange(n) // blen
    return g


def lag_sets(task):
    """B=5 lag sets per method: baselines from t2_real/decoding.csv, ATEMPO from the decode CSVs."""
    d = pd.read_csv(ROOT / "results" / "t2_real" / "decoding.csv")
    d = d[(d.task == task) & (d.budget == 5)]
    sets = {r.method: [int(x) for x in r.lags.split()] for r in d.itertuples()}
    if task == "rtt":
        a = pd.read_csv(ROOT / "results" / "rtt" / "decoding_fix0.csv")
        sets["atempo"] = [int(x) for x in a[(a.h_ms == 200) & (a.budget == 5) & (a.selector == "atempo")].lags.iloc[0].split()]
    elif task == "nlb_task":
        a = pd.read_csv(ROOT / "results" / "nlb" / "task_decoding_fix0.csv")
        sets["atempo"] = [int(x) // 20 for x in a[(a.h_ms == 200) & (a.budget == 5) & (a.selector == "atempo_cumulative")].lags.iloc[0].split()]
    elif task == "nlb_neural":
        a = pd.read_csv(ROOT / "results" / "nlb" / "neural_decoding_fix0.csv")
        sets["atempo"] = [int(x) // 20 for x in a[(a.feats == "units130") & (a.budget == 5) & (a.selector == "atempo_cumulative")].lags.iloc[0].split()]
    else:
        a = pd.read_csv(ROOT / "results" / "mc_maze" / "lag_sets.csv")
        sets["atempo"] = [int(x) for x in a[(a.phase == "move 0-200 ms") & (a.budget == 5) & (a.selector == "atempo_phase")].lags.iloc[0].split()]
    return sets


def run_rtt():
    import rtt_atempo as m
    from rtt_decode import ridge_fit
    h, LY = 10, 10
    S = m.load()
    parts = {"tr": [], "va": [], "te": []}
    for name, s in S.items():
        Y, X, Z = m.build_rows(s["rel"].astype(float), s["vel"].astype(float), h, k=m.K, l=LY)
        n = len(Y); c1, c2 = int(0.55 * n), int(0.7 * n)
        parts["tr"].append((Y[:c1], X[:c1], Z[:c1])); parts["va"].append((Y[c1:c2], X[c1:c2], Z[c1:c2])); parts["te"].append((Y[c2:], X[c2:], Z[c2:]))
    P = {k: tuple(np.concatenate(a) for a in zip(*v)) for k, v in parts.items()}
    Yte, Xte, Zte = P["te"]
    Ytv = np.r_[P["tr"][0], P["va"][0]]; Xtv = np.r_[P["tr"][1], P["va"][1]]; Ztv = np.r_[P["tr"][2], P["va"][2]]
    cols = lambda lags: np.concatenate([[k * 2, k * 2 + 1] for k in sorted(set([0]) | set(lags))]).astype(int)
    groups = moving_blocks(len(Yte), 50)                      # 1 s blocks of the contiguous tail
    preds = {}
    for name, lags in {**lag_sets("rtt"), "base": [], "all": list(range(1, m.K))}.items():
        c = cols(lags)
        mu, sd, W, b = ridge_fit(np.c_[Ztv, Xtv[:, c]], Ytv)
        p = ((np.c_[Zte, Xte[:, c]] - mu) / sd) @ W + b
        preds[name] = p
    return Yte, groups, preds


def _nlb(task):
    import nlb_subset as m
    from rtt_decode import ridge_fit
    d = m.load()
    if task == "nlb_task":
        src, tgt = d["rel"].astype(float), d["vel"].astype(float)
        Ytr, Xtr, Ztr, _ = m.build_rows(src, tgt, 10, 30, l=10, split=d["split"], keep="train")
        Yva, Xva, Zva, tva = m.build_rows(src, tgt, 10, 30, l=10, split=d["split"], keep="val")
        dx, lam, K = 2, 1.0, 30
        fit = lambda c: ridge_fit(np.c_[Ztr, Xtr[:, c]], Ytr, lam=lam)
        dsn = lambda c: np.c_[Zva, Xva[:, c]]
        cols = lambda lags: np.concatenate([[k * dx, k * dx + 1] for k in sorted(set([0]) | set(lags))]).astype(int)
    else:
        from scipy.ndimage import gaussian_filter1d
        units = gaussian_filter1d(np.sqrt(d["spikes"].astype(float)), sigma=1.0, axis=0, mode="nearest")
        tgt = d["vel"].astype(float)
        Ytr, Xtr, _, _ = m.build_rows(units, tgt, 0, 20, l=1, split=d["split"], keep="train")
        Yva, Xva, _, tva = m.build_rows(units, tgt, 0, 20, l=1, split=d["split"], keep="val")
        dx, lam, K = units.shape[1], 10.0, 20
        fit = lambda c: ridge_fit(Xtr[:, c], Ytr, lam=lam)
        dsn = lambda c: Xva[:, c]
        cols = lambda lags: np.concatenate([np.arange(k * dx, (k + 1) * dx) for k in sorted(set([0]) | set(lags))])
    tva = np.asarray(tva, int)
    groups = np.cumsum(np.r_[0, np.diff(tva) > 1])            # the official 600 ms val chunks
    preds = {}
    for name, lags in {**lag_sets(task), "base": [], "all": list(range(1, K))}.items():
        c = cols(lags)
        mu, sd, W, b = fit(c)
        p = ((dsn(c) - mu) / sd) @ W + b
        preds[name] = p
    return Yva, groups, preds


def run_mcmaze():
    import mcmaze_atempo as m
    from mcmaze_decode import lagged_design, ridge_fit
    d = m.load()
    pcs, vel, valid, phase, trial = d["pcs"][:, :20].astype(float), d["vel"].astype(float), d["valid"], d["phase"].astype(int), d["trial"]
    T, K = len(vel), m.K
    ok = (phase >= 0) & valid
    for j in range(1, K + 1):
        sh = np.zeros(T, bool); sh[j:] = valid[:-j]
        ok &= sh
    trials = np.unique(trial[ok])
    rr = np.random.default_rng(0)
    test_trials = set(rr.choice(trials, size=len(trials) // 5, replace=False).tolist())
    is_test = np.array([t in test_trials for t in trial])
    full = lagged_design(pcs, list(range(1, K + 1)))
    design = lambda lags: np.concatenate([full[:, (k - 1) * 20:k * 20] for k in sorted(lags)], axis=1)
    p3 = m.PHASE_NAMES.index("move 0-200 ms")
    tr = ok & ~is_test & (phase == p3); te = ok & is_test & (phase == p3)
    groups = trial[te]                                        # held-out trials as blocks
    preds = {}
    for name, lags in {**lag_sets("mcmaze"), "all": list(range(1, K + 1))}.items():
        mu, sd, W, b = ridge_fit(design(lags)[tr], vel[tr])
        p = ((design(lags)[te] - mu) / sd) @ W + b
        preds[name] = p
    return vel[te], groups, preds


if __name__ == "__main__":
    ses, dses = {}, {}
    for task, f in [("rtt", run_rtt), ("nlb_task", lambda: _nlb("nlb_task")),
                    ("nlb_neural", lambda: _nlb("nlb_neural")), ("mcmaze", run_mcmaze)]:
        y, groups, preds = f()
        ses[task], dses[task] = boot_all(y, preds, groups)
        print(task, "done", flush=True)
    pd.set_option("display.width", 200)
    print("\nper-cell se:"); print(pd.DataFrame(ses).round(4).to_string())
    print("\npaired se of (method - atempo):"); print(pd.DataFrame(dses).round(4).to_string())
    pd.DataFrame(ses).to_csv(ROOT / "results" / "t2_real" / "bootstrap_se.csv")
    pd.DataFrame(dses).to_csv(ROOT / "results" / "t2_real" / "bootstrap_paired_se.csv")
