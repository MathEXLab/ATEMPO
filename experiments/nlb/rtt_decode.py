"""Random-target reaching, downstream task: forecast hand velocity h bins ahead from its own past plus a BUDGET
of B lags of the target-relative-to-hand input, chosen by each selector. Ridge, R^2 on the last 30% of each
session (time split), averaged over vx and vy.

Selectors (budget B lags out of K = 30, lags 0..29 relative to the forecast origin, 20 ms each):
    atempo        top-B marginal gains of the ATEMPO fit at this horizon, null-corrected (the paper's readout)
    atempo_single top-B lags by the STANDALONE profile I(Y; X_j | Z) from the subset-amortised fit, null-corrected
    atempo_greedy the subset-amortised model's own greedy forward selection (forward passes, no refits)
    xcorr         top-B lags by summed |corr(r_{t-k}, v_{t+h})| over the two source and two target dims (train part)
    recent        lags 0..B-1
    spread        B lags evenly spaced over 0..29
    random        B random lags (mean over 20 draws)
    greedy        forward selection with the ridge in the loop on a validation split of the training part
    all           all 30 lags (ceiling of this model class)

    uv run python experiments/nlb/rtt_decode.py        # -> results/rtt/decoding.csv, lag_sets.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import rtt_atempo as m  # noqa: E402
from atempo.metrics import marginal_gains  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

BUDGETS = [1, 2, 3, 5]
LY = 10
RIDGE = 1.0
N_RANDOM = 20


def ridge_fit(Xtr, Ytr, lam=RIDGE):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xs = (Xtr - mu) / sd
    W = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (Ytr - Ytr.mean(0)))
    return mu, sd, W, Ytr.mean(0)


def ridge_r2(model, Xte, Yte):
    mu, sd, W, b = model
    pred = ((Xte - mu) / sd) @ W + b
    return float(np.mean(1 - ((Yte - pred) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)))


def main(exclude0: bool = False, variant: str = "", fix0: bool = False, features: str = "raw"):
    """features: 'raw' (target relative to hand) or 'diff' / 'ar' (its whitened innovations, coefficients from the
    training part). With whitened features every arm, including the wrapper and cross-correlation, selects and
    forecasts on the whitened lags, and the ATEMPO arm is the PUBLISHED staircase readout fitted on those features."""
    """fix0: lag 0 is part of the base set (own past + current input) for EVERY arm; selectors choose B further lags
    from 1..K-1. ATEMPO's greedy list has lag 0 removed; cross-correlation and gains are re-ranked over 1..K-1; the
    refit wrapper runs with lag 0 forced in."""
    S = m.load()
    if features != "raw":
        from rtt_whiten import whiten
        for s_ in S.values():
            s_["rel"] = whiten(s_["rel"].astype(np.float64), features, int(0.7 * len(s_["rel"]))).astype(np.float32)
    exclude0 = exclude0 or fix0
    allowed = [k for k in range(m.K) if not (exclude0 and k == 0)]
    base_lags = [0] if fix0 else []
    rows, lagrows = [], []
    for h in m.HORIZONS:
        if features == "raw":
            real, null = np.load(m.RESULTS / f"{m.job_name(h, False)}.npz"), np.load(m.RESULTS / f"{m.job_name(h, True)}.npz")
        else:   # the published staircase readout fitted on the whitened features
            real, null = np.load(m.RESULTS / f"whiten_{features}_h{h}.npz"), np.load(m.RESULTS / f"whiten_{features}_h{h}_null.npz")
        gains = marginal_gains(real["M"]).sum(1) - marginal_gains(null["M"]).sum(1)        # (K,) lag index k-1 <-> lag k-1 bins
        whitened = {}
        for mode in ("diff", "ar"):
            fw, fwn = m.RESULTS / f"whiten_{mode}_h{h}.npz", m.RESULTS / f"whiten_{mode}_h{h}_null.npz"
            if fw.exists() and fwn.exists():
                whitened[mode] = marginal_gains(np.load(fw)["M"]).sum(1) - marginal_gains(np.load(fwn)["M"]).sum(1)
        sub = m.RESULTS / f"subset_h{h}{variant}.npz"; subn = m.RESULTS / f"subset_h{h}_null{variant}.npz"
        subset = np.load(sub, allow_pickle=True) if sub.exists() and subn.exists() and features == "raw" else None
        if features != "raw":
            whitened = {}
        if subset is not None:
            single = subset["single"] - np.load(subn, allow_pickle=True)["single"]
            greedy_sets = list((subset["greedy_sets_no0"] if exclude0 and not fix0 and "greedy_sets_no0" in subset.files else subset["greedy_sets"]).astype(int))
            if exclude0 and (fix0 or "greedy_sets_no0" not in subset.files):
                greedy_sets = [k for k in greedy_sets if k != 0]     # with lag 0 in the base set, ATEMPO's list continues after its lag-0 pick
        # rows per session, split by time
        parts = {"tr": [], "va": [], "te": []}
        for name, s in S.items():
            Y, X, Z = m.build_rows(s["rel"].astype(float), s["vel"].astype(float), h, k=m.K, l=LY)
            n = len(Y); c1, c2 = int(0.55 * n), int(0.7 * n)
            parts["tr"].append((Y[:c1], X[:c1], Z[:c1])); parts["va"].append((Y[c1:c2], X[c1:c2], Z[c1:c2])); parts["te"].append((Y[c2:], X[c2:], Z[c2:]))
        P = {k: tuple(np.concatenate(a) for a in zip(*v)) for k, v in parts.items()}
        Ytr, Xtr, Ztr = P["tr"]; Yva, Xva, Zva = P["va"]; Yte, Xte, Zte = P["te"]
        Ytv, Xtv, Ztv = np.r_[Ytr, Yva], np.r_[Xtr, Xva], np.r_[Ztr, Zva]
        dx = 2

        def cols(lags):
            lags = list(lags)
            return np.concatenate([[k * dx, k * dx + 1] for k in lags]).astype(int) if lags else np.array([], int)

        def score(lags):
            c = cols(sorted(set(base_lags) | set(lags)))
            return ridge_r2(ridge_fit(np.c_[Ztv, Xtv[:, c]], Ytv), np.c_[Zte, Xte[:, c]], Yte)

        def score_gb(lags):
            """the same budget given to a nonlinear forecaster (gradient boosting), one model per output dim"""
            c = cols(sorted(set(base_lags) | set(lags))); A, B_ = np.c_[Ztv, Xtv[:, c]], np.c_[Zte, Xte[:, c]]
            r2 = []
            for d in range(Yte.shape[1]):
                gb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(A, Ytv[:, d])
                p = gb.predict(B_); r2.append(1 - ((Yte[:, d] - p) ** 2).sum() / ((Yte[:, d] - Yte[:, d].mean()) ** 2).sum())
            return float(np.mean(r2))

        own = score([])                      # with fix0 this is own past + lag 0, the base every arm shares
        ceiling = score(range(m.K))
        rows.append(dict(h_ms=h * 20, budget=0, selector="own past only" if not fix0 else "base: own past + lag 0", r2=own, r2_gb=score_gb([]), lags=""))
        rows.append(dict(h_ms=h * 20, budget=m.K, selector="all", r2=ceiling, r2_gb=score_gb(range(m.K)), lags=" ".join(map(str, range(m.K)))))
        # cross-correlation scores on the training part
        Yc = Ytr - Ytr.mean(0); xc = np.zeros(m.K)
        for k in range(m.K):
            Xk = Xtr[:, k * dx:(k + 1) * dx]; Xk = Xk - Xk.mean(0)
            xc[k] = np.abs((Xk.T @ Yc) / (np.outer(Xk.std(0) + 1e-8, Yc.std(0) + 1e-8) * len(Yc))).sum()

        def greedy(B):
            chosen = []
            for _ in range(B):
                best, best_r2 = None, -np.inf
                for k in allowed:
                    if k in chosen:
                        continue
                    c = cols(sorted(set(base_lags) | set(chosen + [k])))
                    r2 = ridge_r2(ridge_fit(np.c_[Ztr, Xtr[:, c]], Ytr), np.c_[Zva, Xva[:, c]], Yva)
                    if r2 > best_r2:
                        best, best_r2 = k, r2
                chosen.append(best)
            return sorted(chosen)

        def topB(sc, B):
            order = [k for k in np.argsort(-sc).tolist() if k in allowed]
            return sorted(order[:B])
        lo = 1 if exclude0 else 0
        for B in BUDGETS:
            sets = {"atempo": topB(gains, B), "xcorr": topB(xc, B), "recent": list(range(lo, lo + B)),
                    "spread": sorted(set(np.round(np.linspace(lo, m.K - 1, B)).astype(int).tolist())), "greedy": greedy(B)}
            if subset is not None:
                sets["atempo_single"] = topB(single, B)
                sets["atempo_greedy"] = sorted(greedy_sets[:B])
            for mode, gw in whitened.items():
                sets[f"atempo_white_{mode}"] = topB(gw, B)          # paper's cumulative gains on the whitened source
            for name, lags in sets.items():
                rows.append(dict(h_ms=h * 20, budget=B, selector=name, r2=score(lags), r2_gb=score_gb(lags), lags=" ".join(map(str, lags))))
                lagrows.append(dict(h_ms=h * 20, budget=B, selector=name, lags_ms=" ".join(str(k * 20) for k in lags)))
            rr = [score(sorted(np.random.default_rng(100 + s).choice(allowed, size=B, replace=False).tolist())) for s in range(N_RANDOM)]
            rows.append(dict(h_ms=h * 20, budget=B, selector="random", r2=float(np.mean(rr)), r2_gb=np.nan, lags=""))
    tag = ("_fix0" if fix0 else ("_no0" if exclude0 else "")) + variant + ("" if features == "raw" else f"_feat{features}")
    out = pd.DataFrame(rows); out.to_csv(m.RESULTS / f"decoding{tag}.csv", index=False)
    pd.DataFrame(lagrows).to_csv(m.RESULTS / f"lag_sets{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print("ridge R2"); print(out.pivot_table(index=["h_ms", "selector"], columns="budget", values="r2").round(3).to_string())
    print("\ngradient boosting R2"); print(out.pivot_table(index=["h_ms", "selector"], columns="budget", values="r2_gb").round(3).to_string())
    print("\nlag sets (ms):"); print(pd.DataFrame(lagrows).pivot_table(index=["h_ms", "budget"], columns="selector", values="lags_ms", aggfunc="first").to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--exclude0", action="store_true"); ap.add_argument("--fix0", action="store_true"); ap.add_argument("--variant", default="")
    ap.add_argument("--features", default="raw", choices=["raw", "diff", "ar"])
    a = ap.parse_args(); main(exclude0=a.exclude0, variant=a.variant, fix0=a.fix0, features=a.features)
