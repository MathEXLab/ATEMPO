"""δTE(k, t) at fine resolution over the year, from the WEATHER-5K fit.

w5k_te.py now persists the fitted network (model_<src>_to_<tgt>.pt) so a later
readout is a forward pass, not a refit; runs made before that change have no
stored weights and are refitted ONCE here with the run's own settings, and the
weights stored. The seasonal columns w5k_te.py wrote use four calendar slices;
the main-figure contour wants the same readout at many more positions in the
year. This rebuilds the pooled windows with the run's own seed (so the rows are
identical), and reads δTE(k, t) for k <= --max-k-show over --bins calendar
slices, at the run's conditioning depth.

    python experiments/w5k_fine_time.py --pair TMP TMP --bins 36
        -> results/weather5k/te_h256/fine_time_TMP_to_TMP.npz
           fine_k: (bins, K_show) δTE;  fine_t: slice midpoints, day-of-year fraction
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from atempo.estimator import ATEMPO            # noqa: E402
from w5k_te import VARS, pooled_windows        # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, default=["TMP", "TMP"])
    p.add_argument("--bins", type=int, default=36)
    p.add_argument("--max-k-show", type=int, default=72)
    p.add_argument("--l", type=int, default=0, help="conditioning depth; 0 = the run's max_l (what seasonal_k used)")
    p.add_argument("--mc-iters", type=int, default=10)
    p.add_argument("--suffix", default="", help="appended to the output name, e.g. _b12 for a second binning")
    p.add_argument("--te-dir", type=Path, default=Path("results/weather5k/te_h256"))
    a = p.parse_args()
    import torch
    cfg = json.loads((a.te_dir / "config.json").read_text())
    i, j = VARS.index(a.pair[0]), VARS.index(a.pair[1])
    out = a.te_dir / f"fine_time_{VARS[i]}_to_{VARS[j]}{a.suffix}.npz"

    z = np.load(cfg["npz"]); X, TIM = z["data"], z["time"]
    rows = np.where(TIM[:, 0] <= 2021)[0]                 # TRAIN ONLY, as in w5k_te.py
    assert cfg["time_axis"] == "doy"
    tnorm = ((TIM[rows, 1].astype(np.float64) - 1) / 365.0).astype(np.float64)
    rng = np.random.default_rng(cfg["seed"])
    Y, Xp, Zp, t = pooled_windows(X, rows, tnorm, i, j, cfg["max_k"], cfg["max_l"], cfg["n_samples"], rng)
    assert len(Y) == int(np.load(a.te_dir / f"te_{VARS[i]}_to_{VARS[j]}.npz")["n_windows"]), "row set differs from the run"

    pt = a.te_dir / f"model_{VARS[i]}_to_{VARS[j]}.pt"
    hidden = 0 if cfg.get("hidden", "heuristic") == "heuristic" else int(cfg["hidden"])
    kw = dict(hidden=hidden) if hidden else {}
    if pt.exists():
        ck = torch.load(pt, weights_only=False)
        m = ATEMPO(epochs=0, seed=cfg["seed"], series_time=True, **kw)     # builds data, norm, task table, net: no training
        m.fit(Y, Xp, Zp, k=cfg["max_k"], l=cfg["max_l"], t_series=t)
        m.ema.shadow.load_state_dict(ck["state"])
        for key in ("Y", "X", "Z"):
            assert np.allclose(m._norm[key][0], ck["norm"][key][0]) and np.allclose(m._norm[key][1], ck["norm"][key][1])
        print(f"loaded stored weights {pt}", flush=True)
    else:
        t0 = time.time()
        m = ATEMPO(epochs=cfg["epochs"], seed=cfg["seed"], series_time=True, **kw)
        m.fit(Y, Xp, Zp, k=cfg["max_k"], l=cfg["max_l"], t_series=t)
        torch.save({"state": m.ema.shadow.state_dict(), "K": cfg["max_k"], "L": cfg["max_l"], "norm": m._norm,
                    "hidden": hidden, "epochs": cfg["epochs"]}, pt)
        print(f"no stored weights: refitted in {(time.time() - t0) / 60:.1f} min and saved {pt}", flush=True)

    l = a.l or cfg["max_l"]
    ks = np.arange(1, a.max_k_show + 1)
    edges = np.linspace(0, len(Y), a.bins + 1).astype(int)
    t0 = time.time()
    te = np.array([[m.estimate(mc_iters=a.mc_iters, k=int(k), l=l, window=(int(edges[w]), int(edges[w + 1])))
                    for k in ks] for w in range(a.bins)])                                    # (bins, K_show) TE
    dte = np.diff(np.concatenate([np.zeros((a.bins, 1)), te], axis=1), axis=1)
    fine_t = np.array([t[edges[w]:edges[w + 1]].mean() for w in range(a.bins)])
    np.savez_compressed(out, fine_k=dte, fine_te=te, fine_t=fine_t, ks=ks, l=l, edges=edges,
                        source=VARS[i], target=VARS[j], seconds=time.time() - t0)
    print(f"{VARS[i]} -> {VARS[j]}: {a.bins} slices x {len(ks)} lags at l={l} in {time.time() - t0:.0f}s -> {out}", flush=True)
    print("peak lag (k >= 2) per slice:", (dte[:, 1:].argmax(axis=1) + 2).tolist(), flush=True)


if __name__ == "__main__":
    main()
