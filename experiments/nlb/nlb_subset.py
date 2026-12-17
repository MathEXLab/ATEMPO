"""NLB MC_RTT session: subset-amortised ATEMPO fits for two tasks, on the official train split.

  task     source = target relative to the finger (2-D), target = finger velocity h = 5, 10 bins ahead
           (the reaching lag-selection test, now on the benchmark session)
  neural   source = first 3 PCs of the population rate, target = CURRENT finger velocity (h = 0), lags 0..19 bins
           of neural lead; the conditioning set is the velocity's past from t-1 (the benchmark's decoder has no
           own-past input; the TE readout still conditions on it)

Rows whose target bin is in the official 'train' chunks are used for fitting; the decode script evaluates on 'val'.

    uv run python experiments/nlb/nlb_subset.py --gpus 0 1 2          # 6 fits (task h5, h10; neural h0; each + null)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "mc_rtt" / "mc_rtt_50hz.npz"
RESULTS = ROOT / "results" / "nlb"
L = 5
NULL_SHIFT = 3000
BUDGET = 5
JOBS = {  # name -> (source key, n source dims, K lags, horizon)
    "task_h5": ("rel", 2, 30, 5), "task_h10": ("rel", 2, 30, 10), "neural_h0": ("pcs", 3, 20, 0),
    # the benchmark's decoder has NO own-past input: condition on an independent noise series instead, so that
    # TE(k, l) = I(v_t; X_{0..k-1} | noise) = I(v_t; X_{0..k-1}), the unconditional information the benchmark rewards
    "neural_h0_uncond": ("pcs", 3, 20, 0),
}
FIT = dict(subset_frac=0.5, small_frac=0.5, small_max=3)
EPOCHS = 800


def load():
    d = np.load(DATA, allow_pickle=True)
    n = str(d["sessions"][0])
    return {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith(n + "__")}


def build_rows(src, tgt, h: int, k: int, l: int = L, split=None, keep="train"):
    """Y = v_{t+h}; X = (s_t, s_{t-1}, ..., s_{t-k+1}); Z = velocity past: from t for h >= 1, from t-1 for h = 0.
    Rows are kept when the TARGET bin is in `keep` (official split) and all bins are valid."""
    T = len(tgt); zoff = 1 if h == 0 else 0
    t = np.arange(max(k - 1, l - 1 + zoff), T - h)
    Y = tgt[t + h]
    X = np.concatenate([src[t - j] for j in range(k)], axis=1)
    Z = np.concatenate([tgt[t - zoff - j] for j in range(l)], axis=1)
    sel = np.ones(len(t), bool) if split is None else (split[t + h] == keep)
    sel &= np.isfinite(Y).all(1) & np.isfinite(X).all(1) & np.isfinite(Z).all(1)
    return Y[sel], X[sel], Z[sel], t[sel]


def fit_one(name: str, null: bool, device: str, seed: int = 0) -> Path:
    import torch
    from atempo_subset import SubsetATEMPO

    out = RESULTS / f"{name}{'_null' if null else ''}.npz"
    if out.exists():
        return out
    d = load(); key, dim, K, h = JOBS[name]
    src = d[key][:, :dim].astype(np.float64); tgt = d["vel"].astype(np.float64)
    if null:
        src = np.roll(src, NULL_SHIFT, axis=0)
    Y, X, Z, _ = build_rows(src, tgt, h, K, split=d["split"], keep="train")
    if name.endswith("_uncond"):
        Z = np.random.default_rng(seed).normal(size=(len(Y), L)).astype(np.float64)
    t0 = time.time()
    model = SubsetATEMPO(epochs=EPOCHS, seed=seed, device=device, **FIT)
    model.fit(Y, X, Z, k=K, l=L)
    fit_min = (time.time() - t0) / 60
    M = np.array([[model.estimate(k=kk, l=ll) for ll in range(1, L + 1)] for kk in range(1, K + 1)])
    single = model.single_lag_profile(l=1); single_L = model.single_lag_profile(l=L)
    sets, vals = ([], []) if null else model.greedy_subsets(BUDGET, l=L)
    sets0, vals0 = ([], []) if null else model.greedy_subsets(BUDGET, l=L, exclude=(0,))
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(out, M=M, single=single, single_L=single_L, greedy_sets=np.array(sets), greedy_values=np.array(vals),
             greedy_sets_no0=np.array(sets0), greedy_values_no0=np.array(vals0), K=K, L=L, h=h, source=key, dim=dim,
             n_rows=len(Y), fit_min=fit_min, epochs=EPOCHS, null=null)
    torch.save({"net": model.net.state_dict(), "ema": model.ema.shadow.state_dict(), "norm": model._norm, "K": K, "L": L}, out.with_suffix(".pt"))
    print(f"{out.name:22s} rows={len(Y)} fit {fit_min:.1f} min, readout {(time.time() - t0) / 60 - fit_min:.1f} min [{device}]", flush=True)
    return out


_DEVICE = None


def _init(queue):
    global _DEVICE
    _DEVICE = queue.get()


def _worker(job):
    try:
        fit_one(job[0], job[1], _DEVICE)
    except Exception as e:
        print(f"FAILED {job} on {_DEVICE}: {e!r}", flush=True)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, nargs="+", default=[0])
    ap.add_argument("--jobs", nargs="+", default=list(JOBS))
    a = ap.parse_args()
    jobs = [(n, nl) for n in a.jobs for nl in (False, True) if not (RESULTS / f"{n}{'_null' if nl else ''}.npz").exists()]
    devices = [f"cuda:{g}" for g in a.gpus]
    print(f"{len(jobs)} fits on {devices}", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Manager().Queue()
    for dv in devices:
        q.put(dv)
    with ctx.Pool(min(len(devices), max(len(jobs), 1)), initializer=_init, initargs=(q,)) as pool:
        pool.map(_worker, jobs, chunksize=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
