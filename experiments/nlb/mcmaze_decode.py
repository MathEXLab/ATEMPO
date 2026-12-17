"""MC_Maze downstream task: decode hand velocity from a BUDGET of neural lag bins chosen by each selector.

Decoder: ridge from the 20 population PCs at the selected lag bins (plus an intercept) to (vx, vy),
fitted and scored on disjoint trials (80/20 split by trial id), R^2 averaged over vx and vy. One decoder
per phase for every selector, so the only difference between arms is WHICH lag bins the phase's decoder
sees. Selectors (budget B bins out of K = 20, i.e. 20..400 ms of neural lead):

    atempo_phase   top-B marginal gains of the phase-conditioned ATEMPO fit, in that phase
    atempo_pooled  top-B marginal gains of the pooled ATEMPO fit (the paper's lag-only ablation)
    xcorr_phase    top-B lags by summed |corr(PC_i(t-k), v_d(t))| over PCs and velocity dims, within the phase
    xcorr_pooled   the same, pooled over all phases
    recent         lags 1..B (the default of "use the most recent activity")
    spread         B lags evenly spaced over 1..K (a fixed, model-free way to avoid redundant bins)
    random         B lags drawn at random (mean over 20 draws)
    greedy         forward selection with the decoder in the loop: at each step add the lag that most raises
                   validation R^2 (validation = 25% of the TRAINING trials); the wrapper oracle
    all            all K lags (no budget: the ceiling of this decoder class)

    uv run python experiments/nlb/mcmaze_decode.py          # -> results/mc_maze/decoding.csv, lag_sets.csv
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

import mcmaze_atempo as m  # noqa: E402
from atempo.metrics import marginal_gains  # noqa: E402

BUDGETS = [1, 2, 3, 5]
D_DEC = 20
RIDGE = 1.0
N_RANDOM = 20


def lagged_design(pcs: np.ndarray, lags: list[int]) -> np.ndarray:
    """(T, len(lags) * D_DEC): PC vector at t - k for each k in lags (rows < max lag are left as zero)."""
    T = len(pcs)
    cols = []
    for k in lags:
        shifted = np.zeros_like(pcs)
        shifted[k:] = pcs[:-k]
        cols.append(shifted)
    return np.concatenate(cols, axis=1)


def ridge_fit(Xtr, Ytr, lam=RIDGE):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xs = (Xtr - mu) / sd
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    W = np.linalg.solve(A, Xs.T @ (Ytr - Ytr.mean(0)))
    return mu, sd, W, Ytr.mean(0)


def ridge_r2(model, Xte, Yte):
    mu, sd, W, b = model
    pred = ((Xte - mu) / sd) @ W + b
    ss_res = ((Yte - pred) ** 2).sum(0)
    ss_tot = ((Yte - Yte.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - ss_res / ss_tot))


def main():
    d = m.load()
    pcs, vel, valid, phase, trial = d["pcs"][:, :D_DEC].astype(float), d["vel"].astype(float), d["valid"], d["phase"].astype(int), d["trial"]
    T = len(vel)
    # rows usable by a decoder with up to K lags: every bin t-K..t valid and inside the same trial phase set
    ok = (phase >= 0) & valid
    for j in range(1, m.K + 1):
        sh = np.zeros(T, bool); sh[j:] = valid[:-j]
        ok &= sh
    trials = np.unique(trial[ok])
    rng = np.random.default_rng(0)
    test_trials = set(rng.choice(trials, size=len(trials) // 5, replace=False).tolist())
    is_test = np.array([t in test_trials for t in trial])
    full = lagged_design(pcs, list(range(1, m.K + 1)))              # (T, K * D_DEC), column block k-1 = lag k

    def design(lags):
        return np.concatenate([full[:, (k - 1) * D_DEC:k * D_DEC] for k in lags], axis=1)

    # --- selectors -------------------------------------------------------------------------------
    res_phase = np.load(m.RESULTS / "phase.npz"); res_phase_null = np.load(m.RESULTS / "phase_null.npz")
    res_pool = np.load(m.RESULTS / "pooled.npz"); res_pool_null = np.load(m.RESULTS / "pooled_null.npz")
    gains_phase = np.stack([marginal_gains(res_phase["M"][p]).sum(1) for p in range(m.N_PHASES)])          # (7, K)
    gains_phase_null = np.stack([marginal_gains(res_phase_null["M"][p]).sum(1) for p in range(m.N_PHASES)])
    gains_pool = marginal_gains(res_pool["M"]).sum(1)                                                           # (K,)
    gains_pool_null = marginal_gains(res_pool_null["M"]).sum(1)

    def xcorr_scores(mask):
        v = vel[mask] - vel[mask].mean(0)
        out = np.zeros(m.K)
        for k in range(1, m.K + 1):
            Xk = full[mask, (k - 1) * D_DEC:k * D_DEC]; Xk = Xk - Xk.mean(0)
            c = (Xk.T @ v) / (np.outer(Xk.std(0) + 1e-8, v.std(0) + 1e-8) * len(v))
            out[k - 1] = np.abs(c).sum()
        return out

    train_mask = ok & ~is_test
    val_trials = set(rng.choice(sorted(set(trials) - test_trials), size=len(trials) // 5, replace=False).tolist())
    is_val = np.array([t in val_trials for t in trial])
    xc_pool = xcorr_scores(train_mask)
    xc_phase = np.stack([xcorr_scores(train_mask & (phase == p)) for p in range(m.N_PHASES)])

    def topB(scores, B):
        return sorted((np.argsort(-scores)[:B] + 1).tolist())

    def greedy(B, fit_mask, val_mask):
        chosen = []
        for _ in range(B):
            best, best_r2 = None, -np.inf
            for k in range(1, m.K + 1):
                if k in chosen:
                    continue
                lags = sorted(chosen + [k])
                r2 = ridge_r2(ridge_fit(design(lags)[fit_mask], vel[fit_mask]), design(lags)[val_mask], vel[val_mask])
                if r2 > best_r2:
                    best, best_r2 = k, r2
            chosen.append(best)
        return sorted(chosen)

    rows, lagrows = [], []
    for p in range(m.N_PHASES):
        tr = train_mask & (phase == p); te = ok & is_test & (phase == p)
        if tr.sum() < 500 or te.sum() < 100:
            continue
        Ytr, Yte = vel[tr], vel[te]
        ceiling = ridge_r2(ridge_fit(design(range(1, m.K + 1))[tr], Ytr), design(range(1, m.K + 1))[te], Yte)
        rows.append(dict(phase=m.PHASE_NAMES[p], budget=m.K, selector="all", r2=ceiling, lags=" ".join(map(str, range(1, m.K + 1)))))
        # no neural input: the decoder reduces to the training mean (the selectors here get no base input)
        pred0 = np.broadcast_to(Ytr.mean(0), Yte.shape)
        none_r2 = float(np.mean(1 - ((Yte - pred0) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)))
        rows.append(dict(phase=m.PHASE_NAMES[p], budget=0, selector="none (training mean)", r2=none_r2, lags=""))
        for B in BUDGETS:
            sets = {
                "atempo_phase": topB(gains_phase[p] - gains_phase_null[p], B),
                "atempo_pooled": topB(gains_pool - gains_pool_null, B),
                "xcorr_phase": topB(xc_phase[p], B),
                "xcorr_pooled": topB(xc_pool, B),
                "recent": list(range(1, B + 1)),
                "spread": sorted(set(np.round(np.linspace(1, m.K, B)).astype(int).tolist())),
                "greedy": greedy(B, tr & ~is_val, tr & is_val),
            }
            for name, lags in sets.items():
                r2 = ridge_r2(ridge_fit(design(lags)[tr], Ytr), design(lags)[te], Yte)
                rows.append(dict(phase=m.PHASE_NAMES[p], budget=B, selector=name, r2=r2, lags=" ".join(map(str, lags))))
                lagrows.append(dict(phase=m.PHASE_NAMES[p], budget=B, selector=name, lags=" ".join(map(str, lags))))
            rr = []
            for s in range(N_RANDOM):
                lags = sorted(np.random.default_rng(100 + s).choice(m.K, size=B, replace=False) + 1)
                rr.append(ridge_r2(ridge_fit(design(lags)[tr], Ytr), design(lags)[te], Yte))
            rows.append(dict(phase=m.PHASE_NAMES[p], budget=B, selector="random", r2=float(np.mean(rr)), lags=""))
    out = pd.DataFrame(rows)
    out.to_csv(m.RESULTS / "decoding.csv", index=False)
    pd.DataFrame(lagrows).to_csv(m.RESULTS / "lag_sets.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index=["phase"], columns=["selector", "budget"], values="r2").round(3).to_string())
    print("\nmean over movement phases (0-200, 200-400, 400-700 ms):")
    mv = out[out.phase.str.startswith("move")]
    print(mv.pivot_table(index="selector", columns="budget", values="r2").round(3).to_string())


if __name__ == "__main__":
    main()
