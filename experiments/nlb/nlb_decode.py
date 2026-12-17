"""NLB MC_RTT session: downstream comparisons on the official val split.

  task     forecast finger velocity h bins ahead from 10 bins of its own past + a budget of B lags of the target
           input; selectors as in rtt_decode.py (paper readout, subset-model standalone / greedy, cross-correlation,
           recent, spread, random, refit wrapper), with and without lag 0 allowed.
  neural   the benchmark's decoding task: ridge from the population rate to CURRENT finger velocity. Reference
           arms: a single fixed neural lead (sweep 0..380 ms), all 20 lags. Budget arms: the same selectors over
           neural lags, decoder on the 20 PCs (and on all 130 smoothed units for the chosen sets). No own-past
           input, as in the benchmark. R^2 reported as the mean over vx, vy and variance-weighted (sklearn style).

    uv run python experiments/nlb/nlb_decode.py          # -> results/nlb/task_decoding.csv, neural_decoding.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import nlb_subset as m  # noqa: E402
from atempo.metrics import marginal_gains  # noqa: E402
from rtt_decode import ridge_fit  # noqa: E402

BUDGETS = [1, 2, 3, 5]
N_RANDOM = 20
LY = 10


def r2s(pred, Y):
    per = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    w = Y.var(0) / Y.var(0).sum()
    return float(per.mean()), float((per * w).sum())


def predict(model, Xte):
    mu, sd, W, b = model
    return ((Xte - mu) / sd) @ W + b


def run_task(d, h, rows, fix0: bool = False):
    K = 30; src = d["rel"].astype(float); tgt = d["vel"].astype(float)
    base_lags = [0] if fix0 else []
    Ytr, Xtr, Ztr, ttr = m.build_rows(src, tgt, h, K, l=LY, split=d["split"], keep="train")
    Yva, Xva, Zva, tva = m.build_rows(src, tgt, h, K, l=LY, split=d["split"], keep="val")
    real, null = np.load(m.RESULTS / f"task_h{h}.npz", allow_pickle=True), np.load(m.RESULTS / f"task_h{h}_null.npz", allow_pickle=True)
    gains = marginal_gains(real["M"]).sum(1) - marginal_gains(null["M"]).sum(1)
    single = real["single"] - null["single"]
    cut = int(0.8 * len(Ytr)); inner_tr, inner_va = slice(0, cut), slice(cut, None)
    dx = 2
    cols = lambda lags: np.concatenate([[k * dx, k * dx + 1] for k in lags]).astype(int) if len(lags) else np.array([], int)
    def score(lags):
        c = cols(sorted(set(base_lags) | set(lags))); return r2s(predict(ridge_fit(np.c_[Ztr, Xtr[:, c]], Ytr), np.c_[Zva, Xva[:, c]]), Yva)
    Yc = Ytr - Ytr.mean(0); xc = np.zeros(K)
    for k in range(K):
        Xk = Xtr[:, k * dx:(k + 1) * dx]; Xk = Xk - Xk.mean(0)
        xc[k] = np.abs((Xk.T @ Yc) / (np.outer(Xk.std(0) + 1e-8, Yc.std(0) + 1e-8) * len(Yc))).sum()
    for exclude0 in ((True,) if fix0 else (False, True)):
        allowed = [k for k in range(K) if not (exclude0 and k == 0)]
        topB = lambda sc, B: sorted([k for k in np.argsort(-sc).tolist() if k in allowed][:B])
        def greedy(B):
            chosen = []
            for _ in range(B):
                best, best_r2 = None, -np.inf
                for k in allowed:
                    if k in chosen: continue
                    c = cols(sorted(set(base_lags) | set(chosen + [k])))
                    r = r2s(predict(ridge_fit(np.c_[Ztr[inner_tr], Xtr[inner_tr][:, c]], Ytr[inner_tr]), np.c_[Ztr[inner_va], Xtr[inner_va][:, c]]), Ytr[inner_va])[0]
                    if r > best_r2: best, best_r2 = k, r
                chosen.append(best)
            return sorted(chosen)
        gsets = [k for k in real["greedy_sets"].astype(int) if k != 0] if fix0 else list((real["greedy_sets_no0"] if exclude0 else real["greedy_sets"]).astype(int))
        lo = 1 if exclude0 else 0
        rows.append(dict(task="task", h_ms=h * 20, exclude0=exclude0, budget=0, selector="base: own past + lag 0" if fix0 else "own past only", r2=score([])[0], r2w=score([])[1], lags=""))
        rows.append(dict(task="task", h_ms=h * 20, exclude0=exclude0, budget=K, selector="all", r2=score(range(K))[0], r2w=score(range(K))[1], lags=""))
        for B in BUDGETS:
            sets = {"atempo_cumulative": topB(gains, B), "atempo_single": topB(single, B), "atempo_greedy": sorted(gsets[:B]),
                    "xcorr": topB(xc, B), "recent": list(range(lo, lo + B)),
                    "spread": sorted(set(np.round(np.linspace(lo, K - 1, B)).astype(int).tolist())), "greedy_wrapper": greedy(B)}
            for name, lags in sets.items():
                r, rw = score(lags); rows.append(dict(task="task", h_ms=h * 20, exclude0=exclude0, budget=B, selector=name, r2=r, r2w=rw, lags=" ".join(str(k * 20) for k in lags)))
            rr = [score(sorted(np.random.default_rng(100 + s).choice(allowed, size=B, replace=False).tolist()))[0] for s in range(N_RANDOM)]
            rows.append(dict(task="task", h_ms=h * 20, exclude0=exclude0, budget=B, selector="random", r2=float(np.mean(rr)), r2w=np.nan, lags=""))


def run_neural(d, rows, fix0: bool = False):
    """fix0: the current neural bin (lag 0) is in every decoder's base; selectors choose B further lags from 1..K-1."""
    K = 20; tgt = d["vel"].astype(float)
    base_lags = [0] if fix0 else []
    allowed = [k for k in range(K) if not (fix0 and k == 0)]
    real, null = np.load(m.RESULTS / "neural_h0.npz", allow_pickle=True), np.load(m.RESULTS / "neural_h0_null.npz", allow_pickle=True)
    gains = marginal_gains(real["M"]).sum(1) - marginal_gains(null["M"]).sum(1); single = real["single"] - null["single"]
    gsets = [k for k in real["greedy_sets"].astype(int) if k in allowed]
    # the benchmark decoder has no own-past input: the matching TE quantity is the UNCONDITIONAL one (noise-conditioned fit)
    fu, fun = m.RESULTS / "neural_h0_uncond.npz", m.RESULTS / "neural_h0_uncond_null.npz"
    uncond = None
    if fu.exists():
        ru = np.load(fu, allow_pickle=True); nu = np.load(fun, allow_pickle=True) if fun.exists() else None
        uncond = dict(single=ru["single"] - (nu["single"] if nu is not None else 0), gsets=[k for k in ru["greedy_sets"].astype(int) if k in allowed],
                      gains=marginal_gains(ru["M"]).sum(1) - (marginal_gains(nu["M"]).sum(1) if nu is not None else 0))
    from scipy.ndimage import gaussian_filter1d
    units = gaussian_filter1d(np.sqrt(d["spikes"].astype(float)), sigma=1.0, axis=0, mode="nearest")
    feats = {"pcs20": d["pcs"][:, :20].astype(float), "units130": units}
    for fname, F in feats.items():
        dx = F.shape[1]
        Ytr, Xtr, _, _ = m.build_rows(F, tgt, 0, K, l=1, split=d["split"], keep="train")
        Yva, Xva, _, _ = m.build_rows(F, tgt, 0, K, l=1, split=d["split"], keep="val")
        cols = lambda lags: np.concatenate([np.arange(k * dx, (k + 1) * dx) for k in lags]) if len(lags) else np.array([], int)
        def score(lags):
            c = cols(sorted(set(base_lags) | set(lags))); return r2s(predict(ridge_fit(Xtr[:, c], Ytr, lam=10.0), Xva[:, c]), Yva)
        if fix0:
            r, rw = score([]); rows.append(dict(task="neural", feats=fname, budget=0, selector="base: lag 0 only", r2=r, r2w=rw, lags="0"))
        for k in range(K):                       # the benchmark-style single fixed lag, swept
            r, rw = score([k]); rows.append(dict(task="neural", feats=fname, budget=1, selector=f"fixed lag {k*20} ms", r2=r, r2w=rw, lags=str(k * 20)))
        r, rw = score(range(K)); rows.append(dict(task="neural", feats=fname, budget=K, selector="all 20 lags", r2=r, r2w=rw, lags=""))
        Yc = Ytr - Ytr.mean(0); xc = np.zeros(K)
        for k in range(K):
            Xk = Xtr[:, k * dx:(k + 1) * dx]; Xk = Xk - Xk.mean(0)
            xc[k] = np.abs((Xk.T @ Yc) / (np.outer(Xk.std(0) + 1e-8, Yc.std(0) + 1e-8) * len(Yc))).sum()
        cut = int(0.8 * len(Ytr)); itr, iva = slice(0, cut), slice(cut, None)
        def greedy(B):
            chosen = []
            for _ in range(B):
                best, best_r2 = None, -np.inf
                for k in allowed:
                    if k in chosen: continue
                    c = cols(sorted(set(base_lags) | set(chosen + [k])))
                    r = r2s(predict(ridge_fit(Xtr[itr][:, c], Ytr[itr], lam=10.0), Xtr[iva][:, c]), Ytr[iva])[0]
                    if r > best_r2: best, best_r2 = k, r
                chosen.append(best)
            return sorted(chosen)
        topB = lambda sc, B: sorted([k for k in np.argsort(-sc).tolist() if k in allowed][:B])
        lo = 1 if fix0 else 0
        for B in BUDGETS:
            sets = {"atempo_cumulative": topB(gains, B), "atempo_single": topB(single, B), "atempo_greedy": sorted(gsets[:B]), "xcorr": topB(xc, B),
                    "recent": list(range(lo, lo + B)), "spread": sorted(set(np.round(np.linspace(lo, K - 1, B)).astype(int).tolist())), "greedy_wrapper": greedy(B)}
            if uncond is not None:
                sets["atempo_uncond_cumulative"] = topB(uncond["gains"], B)
                sets["atempo_uncond_single"] = topB(uncond["single"], B)
                sets["atempo_uncond_greedy"] = sorted(uncond["gsets"][:B])
            for name, lags in sets.items():
                r, rw = score(lags); rows.append(dict(task="neural", feats=fname, budget=B, selector=name, r2=r, r2w=rw, lags=" ".join(str(k * 20) for k in lags)))
            rr = [score(sorted(np.random.default_rng(100 + s).choice(allowed, size=B, replace=False).tolist()))[0] for s in range(N_RANDOM)]
            rows.append(dict(task="neural", feats=fname, budget=B, selector="random", r2=float(np.mean(rr)), r2w=np.nan, lags=""))


def main(fix0: bool = False):
    d = m.load(); rows = []
    for h in (5, 10):
        if (m.RESULTS / f"task_h{h}.npz").exists() and (m.RESULTS / f"task_h{h}_null.npz").exists():
            run_task(d, h, rows, fix0=fix0)
    task = pd.DataFrame([r for r in rows if r["task"] == "task"])
    if len(task):
        task.to_csv(m.RESULTS / ("task_decoding_fix0.csv" if fix0 else "task_decoding.csv"), index=False)
        pd.set_option("display.width", 220)
        for ex in (False, True):
            print(f"\nTASK: ridge R2 on the official val split, lag 0 {'excluded' if ex else 'allowed'}")
            print(task[(task.exclude0 == ex) & task.budget.between(1, 5)].pivot_table(index=["h_ms", "selector"], columns="budget", values="r2").round(3).to_string())
            print(task[(task.exclude0 == ex) & task.budget.isin([0, 30])].pivot_table(index="h_ms", columns="selector", values="r2").round(3).to_string())
    nrows = []
    if (m.RESULTS / "neural_h0.npz").exists() and (m.RESULTS / "neural_h0_null.npz").exists():
        run_neural(d, nrows, fix0=fix0)
        neural = pd.DataFrame(nrows); neural.to_csv(m.RESULTS / ("neural_decoding_fix0.csv" if fix0 else "neural_decoding.csv"), index=False)
        for fname in neural.feats.unique():
            sub = neural[neural.feats == fname]
            fixed = sub[sub.selector.str.startswith("fixed")]
            print(f"\nNEURAL ({fname}): fixed single lag sweep, R2 (mean / variance-weighted): best {fixed.loc[fixed.r2.idxmax(), 'selector']} -> {fixed.r2.max():.3f} / {fixed.loc[fixed.r2.idxmax(), 'r2w']:.3f}; lag 0: {fixed.iloc[0].r2:.3f}; all 20 lags: {sub[sub.selector == 'all 20 lags'].r2.iloc[0]:.3f} / {sub[sub.selector == 'all 20 lags'].r2w.iloc[0]:.3f}")
            print(sub[~sub.selector.str.startswith("fixed") & sub.budget.between(1, 5)].pivot_table(index="selector", columns="budget", values="r2").round(3).to_string())
            print(sub[~sub.selector.str.startswith("fixed") & sub.budget.isin([1, 3])].pivot_table(index="selector", columns="budget", values="lags", aggfunc="first").to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--fix0", action="store_true"); a = ap.parse_args(); main(fix0=a.fix0)
