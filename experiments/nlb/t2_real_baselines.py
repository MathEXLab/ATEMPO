"""The paper's T2 baseline estimators (all but TENDE) as lag selectors on the four real tasks of
results/paper_tables/A_real_budget5.tex, under the same fix0 protocol and the same ridge evaluation.

For each task and estimator we build the cumulative curve TE(k) over the candidate lags (the same object the
synthetic benchmark builds along its k axis) and read the per-lag profile off its differences; the top-B lags are
then scored by the task's own evaluation, reproduced exactly from rtt_decode / nlb_decode / mcmaze_decode (a
self-check asserts the stored 'recent' arm is reproduced to 1e-6 before any baseline row is written).

Estimator use follows the paper: window-based methods (MINE, CCMI, NJEE, NPEET) see the task's real conditioning
set (the base every decoder gets: own past + lag 0, lag 0 only, or nothing); the univariate methods (PCMI, DTW,
Liang-Kleeman) are ports of their atempo.baselines profile functions that respect the train split and the horizon,
applied to the first principal component of a multivariate source and summed over target dimensions. No null
correction: only the ranking is consumed, and the baselines' profiles enter T2 uncorrected as well. MC_Maze is
phase-conditioned for the window methods (as the table's ATEMPO/xcorr arms are) and pooled for the univariate
ones, which cannot be restricted to 10-bin phase segments.

Resumable: one JSON per (task, method) under results/t2_real/. Evaluation -> results/t2_real/decoding.csv.

    uv run python experiments/nlb/t2_real_baselines.py [--tasks ...] [--methods ...] [--eval-only]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))

from atempo.baselines import (_ordinal_symbols, _mm_entropy, _join, _liang_flows,  # noqa: E402
                              _mine_mi, ccmi_from_windows, njee_from_windows)

OUT = ROOT / "results" / "t2_real"
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["pcmi", "dtw", "liang", "mine", "ccmi", "njee", "npeet", "tende"]
TASKS = ["rtt", "nlb_task", "nlb_neural", "mcmaze"]
BUDGETS = [1, 2, 3, 5]
N_EST = 12000        # training rows per window-method estimate
N_NPEET = 3000       # NPEET's kNN CMI is O(n^2)-ish in high dimension
RNG = np.random.default_rng(0)


def pc1(X, rows):
    """First principal component of X fitted on `rows`, applied to all of X; returns a 1-D series."""
    X = np.asarray(X, float)
    if X.ndim == 1 or X.shape[1] == 1:
        return X.ravel()
    mu = X[rows].mean(0)
    _, _, Vt = np.linalg.svd(X[rows] - mu, full_matrices=False)
    return (X - mu) @ Vt[0]


# ---------------------------------------------------------------------------------------------------------------
# task definitions: windows for the window methods, (series, masks) for the univariate ones, and the evaluation
# ---------------------------------------------------------------------------------------------------------------

def build_rtt():
    import rtt_atempo as m
    from rtt_decode import ridge_fit, ridge_r2
    h, LY = 10, 10
    S = m.load()
    parts = {"tr": [], "va": [], "te": []}
    for name, s in S.items():
        Y, X, Z = m.build_rows(s["rel"].astype(float), s["vel"].astype(float), h, k=m.K, l=LY)
        n = len(Y); c1, c2 = int(0.55 * n), int(0.7 * n)
        parts["tr"].append((Y[:c1], X[:c1], Z[:c1])); parts["va"].append((Y[c1:c2], X[c1:c2], Z[c1:c2])); parts["te"].append((Y[c2:], X[c2:], Z[c2:]))
    P = {k: tuple(np.concatenate(a) for a in zip(*v)) for k, v in parts.items()}
    Ytr, Xtr, Ztr = P["tr"]; Yte, Xte, Zte = P["te"]
    Ytv, Xtv, Ztv = np.r_[P["tr"][0], P["va"][0]], np.r_[P["tr"][1], P["va"][1]], np.r_[P["tr"][2], P["va"][2]]
    dx, K = 2, m.K
    cols = lambda lags: np.concatenate([[k * dx, k * dx + 1] for k in sorted(lags)]).astype(int)

    def ev(lags):
        c = cols(set([0]) | set(lags))
        return ridge_r2(ridge_fit(np.c_[Ztv, Xtv[:, c]], Ytv), np.c_[Zte, Xte[:, c]], Yte)

    # univariate series: the single session; estimation mask = forecast origins whose window went into 'tr'
    s0 = next(iter(S.values()))
    src1 = pc1(s0["rel"].astype(float), slice(0, int(0.55 * len(s0["rel"]))))
    tgt = s0["vel"].astype(float)
    # build_rows origins: t = K-1 .. T-h-1 (window t-k, label t+h); the first 55% of those went to 'tr'
    T = len(tgt); origins = np.arange(K - 1, T - h)
    est_origins = origins[:int(0.55 * len(origins))]
    return dict(K=K, h=h, cand=list(range(1, K)),
                win=dict(Y=Ytr, X=Xtr, Z=np.c_[Ztr, Xtr[:, :dx]], dx=dx),
                uni=dict(src=src1, tgt=tgt, origins=est_origins),
                ev=ev, check=("rtt/decoding_fix0.csv", dict(h_ms=200, budget=5, selector="recent")))


def _nlb_common():
    import nlb_subset as m
    return m, m.load()


def build_nlb_task():
    m, d = _nlb_common()
    from rtt_decode import ridge_fit
    h, K, LY, dx = 10, 30, 10, 2
    src, tgt = d["rel"].astype(float), d["vel"].astype(float)
    Ytr, Xtr, Ztr, ttr = m.build_rows(src, tgt, h, K, l=LY, split=d["split"], keep="train")
    Yva, Xva, Zva, _ = m.build_rows(src, tgt, h, K, l=LY, split=d["split"], keep="val")
    cols = lambda lags: np.concatenate([[k * dx, k * dx + 1] for k in sorted(lags)]).astype(int)

    def ev(lags):
        c = cols(set([0]) | set(lags))
        mu, sd, W, b = ridge_fit(np.c_[Ztr, Xtr[:, c]], Ytr)
        pred = ((np.c_[Zva, Xva[:, c]] - mu) / sd) @ W + b
        return float((1 - ((Yva - pred) ** 2).sum(0) / ((Yva - Yva.mean(0)) ** 2).sum(0)).mean())

    src1 = pc1(src, np.asarray(d["split"]) == "train")
    return dict(K=K, h=h, cand=list(range(1, K)),
                win=dict(Y=Ytr, X=Xtr, Z=np.c_[Ztr, Xtr[:, :dx]], dx=dx),
                uni=dict(src=src1, tgt=tgt, origins=np.asarray(ttr, int)),
                ev=ev, check=("nlb/task_decoding_fix0.csv", dict(h_ms=200, budget=5, selector="recent")))


def build_nlb_neural():
    m, d = _nlb_common()
    from rtt_decode import ridge_fit
    from scipy.ndimage import gaussian_filter1d
    K, tgt = 20, d["vel"].astype(float)
    units = gaussian_filter1d(np.sqrt(d["spikes"].astype(float)), sigma=1.0, axis=0, mode="nearest")
    pcs = d["pcs"][:, :20].astype(float)
    Ytr_u, Xtr_u, _, _ = m.build_rows(units, tgt, 0, K, l=1, split=d["split"], keep="train")
    Yva_u, Xva_u, _, _ = m.build_rows(units, tgt, 0, K, l=1, split=d["split"], keep="val")
    Ytr_p, Xtr_p, _, ttr = m.build_rows(pcs, tgt, 0, K, l=1, split=d["split"], keep="train")
    du = units.shape[1]
    cols = lambda lags, dd: np.concatenate([np.arange(k * dd, (k + 1) * dd) for k in sorted(lags)])

    def ev(lags):
        c = cols(set([0]) | set(lags), du)
        mu, sd, W, b = ridge_fit(Xtr_u[:, c], Ytr_u, lam=10.0)
        pred = ((Xva_u[:, c] - mu) / sd) @ W + b
        return float((1 - ((Yva_u - pred) ** 2).sum(0) / ((Yva_u - Yva_u.mean(0)) ** 2).sum(0)).mean())

    dp = pcs.shape[1]
    src1 = pc1(pcs, np.asarray(d["split"]) == "train")
    return dict(K=K, h=0, cand=list(range(1, K)),
                win=dict(Y=Ytr_p, X=Xtr_p, Z=Xtr_p[:, :dp], dx=dp),
                uni=dict(src=src1, tgt=tgt, origins=np.asarray(ttr, int)),
                ev=ev, check=("nlb/neural_decoding_fix0.csv", dict(feats="units130", budget=5, selector="recent")))


def build_mcmaze():
    import mcmaze_atempo as m
    from mcmaze_decode import lagged_design, ridge_fit, ridge_r2
    d = m.load()
    pcs, vel, valid, phase, trial = d["pcs"][:, :20].astype(float), d["vel"].astype(float), d["valid"], d["phase"].astype(int), d["trial"]
    T, K = len(vel), m.K
    ok = (phase >= 0) & valid
    for j in range(1, K + 1):
        sh = np.zeros(T, bool); sh[j:] = valid[:-j]
        ok &= sh
    trials = np.unique(trial[ok])
    rng = np.random.default_rng(0)                       # the exact split of mcmaze_decode.py
    test_trials = set(rng.choice(trials, size=len(trials) // 5, replace=False).tolist())
    is_test = np.array([t in test_trials for t in trial])
    full = lagged_design(pcs, list(range(1, K + 1)))
    design = lambda lags: np.concatenate([full[:, (k - 1) * 20:k * 20] for k in sorted(lags)], axis=1)
    p = m.PHASE_NAMES.index("move 0-200 ms")
    tr = ok & ~is_test & (phase == p); te = ok & is_test & (phase == p)

    def ev(lags):
        return ridge_r2(ridge_fit(design(lags)[tr], vel[tr]), design(lags)[te], vel[te])

    src1 = pc1(pcs, ok & ~is_test)
    return dict(K=K, h=0, cand=list(range(1, K + 1)),
                win=dict(Y=vel[tr], X=np.concatenate([full[tr, (k - 1) * 20:k * 20] for k in range(1, K + 1)], axis=1),
                         Z=None, dx=20, lag_base=1),
                uni=dict(src=src1, tgt=vel, origins=np.flatnonzero(ok & ~is_test)),
                ev=ev, check=("mc_maze/decoding.csv", dict(phase="move 0-200 ms", budget=5, selector="recent")))


BUILDERS = dict(rtt=build_rtt, nlb_task=build_nlb_task, nlb_neural=build_nlb_neural, mcmaze=build_mcmaze)


# ---------------------------------------------------------------------------------------------------------------
# window methods: cumulative TE(k) over the candidate lags, profile = differences
# ---------------------------------------------------------------------------------------------------------------

def window_profile(task, method):
    w = task["win"]; dx = w["dx"]; base = w.get("lag_base", 0)
    Y, X, Z = np.asarray(w["Y"], float), np.asarray(w["X"], float), w["Z"]
    n = len(Y)
    cap = N_NPEET if method == "npeet" else N_EST
    sub = np.random.default_rng(0).choice(n, size=min(cap, n), replace=False)
    Y = Y[sub]; X = X[sub]; Z = None if Z is None else np.asarray(Z, float)[sub]
    blocks = {k: X[:, (k - base) * dx:(k - base + 1) * dx] for k in task["cand"]}
    part_f = OUT / f"{task['name']}_{method}.partial.json"
    curve = json.loads(part_f.read_text()) if part_f.exists() else []   # TE(k) so far, per-cell resume
    gains, prev = {}, 0.0
    for i, k in enumerate(task["cand"]):
        if i < len(curve):
            te = curve[i]
            gains[k] = float(te - prev); prev = te
            continue
        Xc = np.concatenate([blocks[j] for j in task["cand"][:i + 1]], axis=1)
        if method == "tende":
            from atempo.estimator import ATEMPO as _TENDE          # the published per-cell estimator
            # no conditioning set -> a noise column (a zero-variance constant breaks the z-scoring)
            Zc = Z if Z is not None else np.random.default_rng(0).standard_normal((len(Y), 1))
            m_ = _TENDE(seed=0).fit(Y, Xc, Zc, k=i + 1, l=max(1, Zc.shape[1] // Y.shape[1]))
            te = float(m_.estimate(mc_iters=10))
        elif method == "mine":
            te = _mine_mi(Y, Xc if Z is None else np.concatenate([Xc, Z], 1)) - (0.0 if Z is None else _mine_mi(Y, Z))
        elif method == "ccmi":
            te = ccmi_from_windows(Y, Xc, Z if Z is not None else np.zeros((len(Y), 1)))
        elif method == "njee":
            te = sum(njee_from_windows(Y[:, d_], Xc, Z if Z is not None else np.zeros((len(Y), 1))) for d_ in range(Y.shape[1]))
        elif method == "npeet":
            from npeet import entropy_estimators as ee
            te = (ee.cmi(Y.tolist(), Xc.tolist(), Z.tolist(), k=3) * np.log(2.0) if Z is not None
                  else ee.mi(Y.tolist(), Xc.tolist(), k=3) * np.log(2.0))
        else:
            raise ValueError(method)
        gains[k] = float(te - prev); prev = te
        curve.append(float(te)); part_f.write_text(json.dumps(curve))
        print(f"    k={k} TE={te:+.4f}", flush=True)
    part_f.unlink(missing_ok=True)
    return gains


# ---------------------------------------------------------------------------------------------------------------
# univariate methods, masked ports of the atempo.baselines profile functions (train split and horizon respected)
# ---------------------------------------------------------------------------------------------------------------

def pcmi_prof(task, l=1, m_=3):
    u = task["uni"]; h = task["h"]; s = np.asarray(u["src"], float); Yt = np.asarray(u["tgt"], float)
    sym_s = _ordinal_symbols(s, m_)
    gains = {k: 0.0 for k in task["cand"]}
    for d_ in range(Yt.shape[1]):
        sym_y = _ordinal_symbols(Yt[:, d_], m_)
        for j in task["cand"]:
            i = u["origins"]
            i = i[(i - j >= 0) & (i + h < len(s)) & (i - l >= 0)]
            i = i[(sym_y[i + h] >= 0) & (sym_s[i - j] >= 0)]
            for dd in range(1, l + 1):
                i = i[sym_y[i - dd] >= 0]
            if len(i) < 50:
                continue
            Yl = sym_y[i + h]; Xl = sym_s[i - j]; Zl = _join(*[sym_y[i - dd] for dd in range(1, l + 1)])
            gains[j] += (_mm_entropy(_join(Yl, Zl)) + _mm_entropy(_join(Xl, Zl))
                         - _mm_entropy(_join(Xl, Yl, Zl)) - _mm_entropy(Zl))
    return gains


def liang_prof(task):
    u = task["uni"]; h = task["h"]; s = np.asarray(u["src"], float); Yt = np.asarray(u["tgt"], float)
    gains = {k: 0.0 for k in task["cand"]}
    for j in task["cand"]:
        shift = j + h - 1 if j + h >= 1 else 0           # their k-1 convention at effective delay j+h
        for d_ in range(Yt.shape[1]):
            i = u["origins"] + h                          # target times
            i = i[(i - shift >= 0) & (i + 1 < len(s)) & (i + 1 - shift >= 0)]
            x = np.c_[Yt[i, d_], s[i - shift]]
            x1 = np.c_[Yt[i + 1, d_], s[i + 1 - shift]]
            n = len(x)
            if n < 100:
                continue
            dxv = x1 - x
            xc = x - x.mean(0); dxc = dxv - dxv.mean(0)
            C = xc.T @ xc / max(n - 1, 1); C_d = xc.T @ dxc / max(n - 1, 1)
            a_hat = np.linalg.pinv(C) @ C_d
            if abs(C[0, 0]) > 1e-300:
                gains[j] += abs(float(a_hat[1, 0] * C[0, 1] / C[0, 0]))
    return gains


def dtw_prof(task, band=64):
    from dtaidistance import dtw as dtwlib
    u = task["uni"]; h = task["h"]; s = np.asarray(u["src"], float); Yt = np.asarray(u["tgt"], float)
    z = lambda a: np.ascontiguousarray((a - a.mean()) / (a.std() + 1e-12))
    a = z(s); a = np.ascontiguousarray(np.diff(a, prepend=a[0]))
    tset = set((u["origins"] + h).tolist())
    gains = {k: 0.0 for k in task["cand"]}
    for d_ in range(Yt.shape[1]):
        b = z(Yt[:, d_]); b = np.ascontiguousarray(np.diff(b, prepend=b[0]))
        path = dtwlib.warping_path(a, b, window=max(4, band), use_c=True)
        off = np.array([tj - ti for ti, tj in path if tj in tset])
        if not len(off):
            continue
        for j in task["cand"]:
            gains[j] += float((off == j + h).sum() / len(off))
    return gains


UNIVARIATE = dict(pcmi=pcmi_prof, liang=liang_prof, dtw=dtw_prof)


# ---------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    rows = []
    for tname in a.tasks:
        print(f"== {tname}", flush=True)
        task = BUILDERS[tname](); task["name"] = tname
        # self-check: reproduce the stored 'recent' arm before writing any baseline row
        f, q = task["check"]
        ref = pd.read_csv(ROOT / "results" / f)
        for key, val in q.items():
            ref = ref[ref[key] == val]
        lo = task["cand"][0]
        got = task["ev"](list(range(lo, lo + 5)))
        assert abs(got - float(ref.r2.iloc[0])) < 1e-6, (tname, got, float(ref.r2.iloc[0]))
        print(f"   self-check ok: recent B=5 -> {got:.6f}", flush=True)
        for method in a.methods:
            jf = OUT / f"{tname}_{method}.json"
            if jf.exists():
                gains = {int(k): v for k, v in json.loads(jf.read_text())["gains"].items()}
            elif a.eval_only:
                continue
            else:
                print(f"  -- {method}", flush=True)
                t0 = time.time()
                gains = UNIVARIATE[method](task) if method in UNIVARIATE else window_profile(task, method)
                jf.write_text(json.dumps({"gains": {str(k): v for k, v in gains.items()}, "sec": time.time() - t0}))
                print(f"  -- {method} done in {time.time() - t0:.0f}s", flush=True)
            order = sorted(task["cand"], key=lambda k: -gains[k])
            for B in BUDGETS:
                lags = sorted(order[:B])
                rows.append(dict(task=tname, method=method, budget=B, r2=task["ev"](lags), lags=" ".join(map(str, lags))))
                print(f"     {method} B={B}: {rows[-1]['r2']:.3f}  lags {rows[-1]['lags']}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "decoding.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index=["task", "method"], columns="budget", values="r2").round(3).to_string())
    print("wrote", OUT / "decoding.csv", flush=True)


if __name__ == "__main__":
    main()
