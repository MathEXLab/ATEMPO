"""TE(k, l, t) lag profiles on WEATHER-5K — one fit per ordered variable pair.

WHY ONE FIT
-----------
ATEMPO conditions the score network on series time, so the parameters are shared
across the whole recording and only the Monte Carlo EXPECTATION is localised
(estimator.py: "Parameters are shared across the recording; the expectation is
not"). A window is therefore a readout choice, not a fitting choice: one fit
yields the global lag profile, the conditioning-depth columns, and any seasonal
slice we care to ask for. Nothing here refits per window.

Each fit produces, and this script saves, all three:
  1a  global column    dTE(k) over the whole train span      -> the lag ranking
  1b  l-columns        the same k profile at l = 1, 6, 12, 24 -> is the ranking
                       stable in conditioning depth, or is it just autocorrelation?
  1c  seasonal columns the k profile per quarter              -> season-specific sets

POOLING ACROSS STATIONS
-----------------------
TE is an expectation over (Y_t, X_past, Y_past) triplets, and triplets need not
be contiguous, so windows from many stations can be pooled. Two details make
that correct rather than convenient:

  * windows are built PER STATION and then concatenated. Concatenating the raw
    series first would let each station boundary manufacture 336 windows that
    straddle two stations.
  * the pooled windows are SORTED BY THE TIME AXIS and that value is passed as
    `t_series`. Without this, rows are station-major, so the row slice
    `window=(lo, hi)` used for a seasonal readout would select one station
    rather than one season, and the series-time embedding would be fed a
    station index dressed up as a time.

THE TIME AXIS IS DAY-OF-YEAR, NOT ELAPSED TIME
----------------------------------------------
Sorting by absolute time makes a row slice a chronological EPOCH (2014-15,
2016-17, ...), which asks whether the lag structure drifted over eight years --
not a question weather has an interesting answer to. Sorting by day-of-year
makes a row slice a SEASON pooled over all years, which is the physically
expected variation: winter is synoptic-driven, summer diurnal and convective.
So day-of-year is what conditions the network and what the readout slices.
Pass --time-axis chrono to test drift instead.

SELF PAIRS (i == j)
-------------------
For a variable against itself the quantity is I(Y_t; Y_{1:k} | Y_{1:l}) -- what
the deeper past adds beyond the recent past. It is identically zero for k <= l
by construction, so the l=24 column carries no information about lags 1..24.
That is why the small-l columns are saved too: for self pairs, which matter most
here (dropping TMP's own history costs +58% MAE), read the l=1 or l=6 column.

LEAKAGE
-------
Fitted on train years (2014-2021) only. Selection must never see val or test.

    python experiments/w5k_te.py --shard 0/4        # one per GPU
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

VARS = ["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP"]
L_COLUMNS = [1, 6, 12, 24]          # conditioning depths read out per fit
N_SEASONS = 4


def provenance() -> dict:
    """Everything needed to tie a result file back to the code that made it."""
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    import torch
    return dict(git_commit=sh("git rev-parse HEAD"),
                git_dirty=sh("git status --porcelain | head -40"),
                python=sys.version.split()[0], numpy=np.__version__,
                torch=torch.__version__,
                cuda=torch.version.cuda or "cpu",
                gpu=(torch.cuda.get_device_name(0)
                     if torch.cuda.is_available() else "cpu"),
                created=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def pooled_windows(X, rows, tnorm, i, j, max_k, max_l, n_target, rng):
    """Build (Y, Xp, Zp, t) by pooling per-station windows, sorted by time."""
    from atempo.estimator import build_te_windows
    S = X.shape[0]
    per = max(1, n_target // S)
    Ys, Xs, Zs, Ts = [], [], [], []
    for s in range(S):
        src = X[s, rows, i].astype(np.float64)
        tgt = X[s, rows, j].astype(np.float64)
        src = (src - src.mean()) / (src.std() + 1e-9)
        tgt = (tgt - tgt.mean()) / (tgt.std() + 1e-9)
        Y, Xp, Zp = build_te_windows(src, tgt, k=max_k, l=max_l)
        # build_te_windows drops the first max(k,l) rows; align times to Y.
        t = tnorm[len(tnorm) - len(Y):]
        if len(Y) > per:
            sel = rng.choice(len(Y), size=per, replace=False)
            Y, Xp, Zp, t = Y[sel], Xp[sel], Zp[sel], t[sel]
        Ys.append(Y); Xs.append(Xp); Zs.append(Zp); Ts.append(t)
    Y = np.concatenate(Ys); Xp = np.concatenate(Xs)
    Zp = np.concatenate(Zs); t = np.concatenate(Ts)
    order = np.argsort(t, kind="stable")   # a row slice is now a slice of the time axis
    return Y[order], Xp[order], Zp[order], t[order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("results/weather5k/stations_300.npz"))
    p.add_argument("--max-k", type=int, default=336)
    p.add_argument("--max-l", type=int, default=24)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--hidden", type=int, default=0,
                   help="score-network width; 0 keeps the built-in heuristic, "
                        "which saturates at 256 for any input above 50 dims and "
                        "so gives our 361-dim problem the width of a 51-dim one")
    p.add_argument("--mc-iters", type=int, default=10)
    p.add_argument("--n-samples", type=int, default=24000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoding", default="",
                   help="non-empty runs tempo_alt (a COPY of atempo) with this "
                        "lag encoding: normed holds the enc(k,l)->enc(0,l) "
                        "distance at 1.0 for every k, which removed the ramp "
                        "entirely on synthetic data")
    p.add_argument("--time-axis", choices=["doy", "chrono"], default="doy",
                   help="doy: a readout window is a SEASON pooled over years; "
                        "chrono: a readout window is an epoch of the 8-year span")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", type=Path, default=Path("results/weather5k/te_h256"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    si, ns = (int(v) for v in a.shard.split("/"))

    z = np.load(a.npz)
    X, TIM = z["data"], z["time"]
    rows = np.where(TIM[:, 0] <= 2021)[0]                 # TRAIN ONLY
    if a.time_axis == "doy":
        tnorm = (TIM[rows, 1].astype(np.float64) - 1) / 365.0
    else:
        tnorm = (rows - rows.min()) / max(rows.max() - rows.min(), 1)
    tnorm = tnorm.astype(np.float64)

    cfg = dict(vars=VARS, max_k=a.max_k, max_l=a.max_l, epochs=a.epochs,
               hidden=a.hidden or "heuristic",
               mc_iters=a.mc_iters, n_samples=a.n_samples, seed=a.seed,
               l_columns=L_COLUMNS, n_seasons=N_SEASONS,
               stations=int(X.shape[0]), npz=str(a.npz),
               train_rows=[int(rows.min()), int(rows.max())],
               series_time=True, time_axis=a.time_axis,
               encoding=a.encoding or "staircase", **provenance())
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))

    jobs = [(i, j) for i in range(5) for j in range(5)]
    jobs = [x for n, x in enumerate(jobs) if n % ns == si]
    print(f"shard {si}/{ns}: {len(jobs)} pairs; K={a.max_k} L={a.max_l} "
          f"epochs={a.epochs}\n{json.dumps({k: cfg[k] for k in ('git_commit','torch','gpu')})}",
          flush=True)

    if a.encoding:
        import tempo_alt.estimator as _E
        _E.ENCODING = a.encoding
        ATEMPO = _E.ATEMPO
    else:
        from atempo.estimator import ATEMPO
    for i, j in jobs:
        out = a.out / f"te_{VARS[i]}_to_{VARS[j]}.npz"
        if out.exists():
            print(f"  skip {VARS[i]}->{VARS[j]} (cached)", flush=True)
            continue
        t0 = time.time()
        rng = np.random.default_rng(a.seed)
        Y, Xp, Zp, t = pooled_windows(X, rows, tnorm, i, j, a.max_k, a.max_l,
                                      a.n_samples, rng)
        kw = dict(hidden=a.hidden) if a.hidden else {}
        m = ATEMPO(epochs=a.epochs, seed=a.seed, series_time=True, **kw)
        m.fit(Y, Xp, Zp, k=a.max_k, l=a.max_l, t_series=t)
        tfit = time.time() - t0

        ks = np.arange(1, a.max_k + 1)
        # 1a/1b: whole-span expectation at each conditioning depth
        glob = np.array([[m.estimate(mc_iters=a.mc_iters, k=int(k), l=int(l))
                          for l in L_COLUMNS] for k in ks])          # (K, |L|)
        # 1c: the same k profile per season. Rows are time-sorted, so a row
        # slice is a calendar slice; at_time defaults to the slice midpoint.
        edges = np.linspace(0, len(Y), N_SEASONS + 1).astype(int)
        seas = np.array([[m.estimate(mc_iters=a.mc_iters, k=int(k), l=a.max_l,
                                     window=(int(edges[w]), int(edges[w + 1])))
                          for k in ks] for w in range(N_SEASONS)])    # (S, K)
        # Persist the fitted network: any readout we think of later (a new
        # conditioning depth, a different season, a surrogate) is then free
        # instead of a refit.
        import torch
        torch.save({"state": m.ema.shadow.state_dict(), "K": a.max_k,
                    "L": a.max_l, "norm": m._norm, "hidden": a.hidden,
                    "epochs": a.epochs},
                   a.out / f"model_{VARS[i]}_to_{VARS[j]}.pt")
        np.savez_compressed(
            out, global_kl=glob, seasonal_k=seas, ks=ks,
            l_columns=np.array(L_COLUMNS), season_edges=edges,
            season_t=np.array([t[edges[w]:edges[w + 1]].mean()
                               for w in range(N_SEASONS)]),
            n_windows=len(Y), source=VARS[i], target=VARS[j],
            fit_seconds=tfit, total_seconds=time.time() - t0)
        print(f"  {VARS[i]:9s} -> {VARS[j]:9s}  n={len(Y)}  fit={tfit:.0f}s  "
              f"total={time.time()-t0:.0f}s  TE(K,l=24)={glob[-1, -1]:.4f}",
              flush=True)
    print(f"shard {si} done -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
