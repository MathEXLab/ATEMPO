"""TENDE (per-cell) and MINE on the SAME pooled data as the amortized TE fits.

Why this exists: an earlier baseline sweep already held VAR and MINE profiles, but
they were fit on 4 concatenated station series while the TE profiles used windows
pooled across all 300 stations, and MINE covered only 61 of the 336 lags. Any
difference there is the data and the grid as much as the estimator, so those
files cannot support a comparison.

Everything here consumes `pooled_windows` from experiments/w5k_te.py -- the exact
windows the amortized fits saw -- and every method is evaluated on one shared
k-grid, so the amortized profile can be subsampled to match rather than enjoying
336 candidates against the baselines' 60.

TENDE is the one that matters. `transfer_entropy(k, l)` fits a FRESH model per
cell, so it has no encoding shared across k and therefore cannot exhibit the
encoding-distance artefact of section 12 by construction. If its profile is flat
where the amortized one ramps -- same data, same windows, same estimand -- the
diagnosis is confirmed on real data by an independent route. If it ramps too, the
explanation is wrong.

MINE is the neural baseline. It has looked unreliable at this dimension
throughout (a negative TE of -0.457 in timing, blow-ups elsewhere), so a poor
result is expected and is weak evidence either way.

    python experiments/w5k_matched.py --method tende --shard 0/4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.w5k_te import VARS, pooled_windows, provenance

# One grid for every method: dense early where the structure is, plus the
# diurnal multiples and the boundary band the artefact lives in.
K_GRID = sorted(set(
    list(range(1, 25))
    + list(range(26, 73, 4))
    + list(range(80, 169, 8))
    + list(range(184, 337, 16))
    + [24, 48, 72, 96, 120, 144, 168, 192, 240, 288, 320, 330, 333, 336]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=Path("results/weather5k/stations_300.npz"))
    p.add_argument("--method", choices=["tende", "mine"], default="tende")
    p.add_argument("--max-k", type=int, default=336)
    p.add_argument("--cond-l", type=int, default=24)
    p.add_argument("--epochs", type=int, default=120,
                   help="per-cell fits train ONE task, not (K+1)*L of them, so "
                        "they need far fewer epochs than the amortized fit")
    p.add_argument("--n-samples", type=int, default=16000)
    p.add_argument("--k-grid", choices=["designed", "full"], default="designed",
                   help="'designed' is a 67-point grid that CONTAINS 24/48/72/"
                        "96/144/168 -- it hands the method the diurnal structure "
                        "it is supposed to discover, so it cannot support a "
                        "discovery comparison. 'full' evaluates every lag 1..336 "
                        "and encodes no prior.")
    p.add_argument("--n-samples-override", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", type=Path, default=Path("results/weather5k/matched"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    si, ns = (int(v) for v in a.shard.split("/"))

    z = np.load(a.npz)
    X, TIM = z["data"], z["time"]
    rows = np.where(TIM[:, 0] <= 2021)[0]                 # TRAIN ONLY
    doy = (TIM[rows, 1].astype(np.float64) - 1) / 365.0

    grid = list(range(1, a.max_k + 1)) if a.k_grid == "full" else K_GRID
    if a.n_samples_override:
        a.n_samples = a.n_samples_override
    (a.out / f"config_{a.method}_{a.k_grid}.json").write_text(json.dumps(dict(
        method=a.method, k_grid_mode=a.k_grid, k_grid=list(map(int, grid)),
        n_grid=len(grid), max_k=a.max_k,
        cond_l=a.cond_l, epochs=a.epochs, n_samples=a.n_samples, seed=a.seed,
        npz=str(a.npz), train_rows=[int(rows.min()), int(rows.max())],
        **provenance()), indent=2))
    jobs = [(i, j) for i in range(5) for j in range(5)]
    jobs = [x for n, x in enumerate(jobs) if n % ns == si]
    print(f"shard {si}/{ns}: {len(jobs)} pairs, {len(grid)} k-values "
          f"({a.k_grid}), method={a.method}, n={a.n_samples}", flush=True)

    for i, j in jobs:
        tag = "" if a.k_grid == "designed" else f"{a.k_grid}_"
        out = a.out / f"{a.method}_{tag}{VARS[i]}_to_{VARS[j]}.npz"
        if out.exists():
            print(f"  skip {VARS[i]}->{VARS[j]}", flush=True)
            continue
        t0 = time.time()
        rng = np.random.default_rng(a.seed)
        # identical windows to the amortized fit; only the estimator differs
        Y, Xp, Zp, _ = pooled_windows(X, rows, doy, i, j, a.max_k, a.cond_l,
                                      a.n_samples, rng)
        prof = np.full(len(grid), np.nan)
        for n_, k in enumerate(grid):
            try:
                if a.method == "tende":
                    from atempo.estimator import ATEMPO
                    m = ATEMPO(epochs=a.epochs, seed=a.seed)
                    # a per-cell fit sees only the first k source lags
                    m.fit(Y, Xp[:, :k], Zp, k=k, l=a.cond_l)
                    prof[n_] = m.estimate(k=k, l=a.cond_l)
                    del m
                else:
                    from atempo.baselines import _mine_mi
                    # I(Y; X_{1:k} | Z) via the MI difference MINE can express
                    yz = np.concatenate([Y, Zp], 1)
                    prof[n_] = (_mine_mi(yz, Xp[:, :k], seed=a.seed)
                                - _mine_mi(Zp, Xp[:, :k], seed=a.seed))
            except Exception as e:
                print(f"    !! k={k}: {type(e).__name__}: {e}", flush=True)
        g = np.diff(np.nan_to_num(prof), prepend=0.0)
        mid = [n_ for n_, k in enumerate(grid) if 150 <= k <= 300]
        ramp = (np.mean(g[-4:]) / (np.mean(np.abs(g[mid])) + 1e-12)) if mid else np.nan
        np.savez_compressed(out, profile=prof, k_grid=np.array(grid),
                            source=VARS[i], target=VARS[j], method=a.method,
                            cond_l=a.cond_l, ramp=ramp, seconds=time.time() - t0)
        print(f"  {VARS[i]:9s} -> {VARS[j]:9s}  TE(k=336)={prof[-1]:+.4f}  "
              f"ramp={ramp:7.2f}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"shard {si} done -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
