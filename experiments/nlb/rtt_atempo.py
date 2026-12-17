"""Random-target reaching: which lags of the target input carry information about FUTURE hand velocity?

Source: target position relative to the hand (2-D). Target: hand velocity (2-D). Horizon h bins ahead
(20 ms bins). Rows are built by hand so that the conditioning set is the velocity's own past up to the
forecast origin t and the source lags are relative to the origin:

    Y = v_{t+h},   Z = (v_t, v_{t-1}, ..., v_{t-L+1}),   X = (r_t, r_{t-1}, ..., r_{t-K+1})

so TE(k, l) = I(v_{t+h}; r_{t..t-k+1} | v_{t..t-l+1}) and the marginal gain over k is the information in
r_{t-k+1}. With a sensorimotor delay of ~250 ms the informative lags should sit at ~(250 ms - h), i.e. a
band away from the origin for short horizons. One fit per horizon, plus a shifted-source null.

    uv run python experiments/nlb/rtt_atempo.py --gpus 0 1 2      # 4 fits (h = 5, 10 bins; real + null)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "rtt" / "rtt_50hz.npz"
RESULTS = ROOT / "results" / "rtt"
K, L = 30, 5                     # 30 source lags = 600 ms; 100 ms of own past
HORIZONS = (5, 10)               # 100 ms, 200 ms
NULL_SHIFT = 3000                # bins = 60 s
EPOCHS = 400


def load():
    d = np.load(DATA, allow_pickle=True)
    names = list(d["sessions"])
    return {n: {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith(n + "__")} for n in names}


def build_rows(src: np.ndarray, tgt: np.ndarray, h: int, k: int = K, l: int = L):
    """Y (N, dy), X (N, k*dx) lag-major (lag 0 first), Z (N, l*dy) lag-major (lag 0 first), for one session."""
    T = len(tgt)
    t = np.arange(k - 1, T - h)                       # forecast origins with full history and a future
    Y = tgt[t + h]
    X = np.concatenate([src[t - j] for j in range(k)], axis=1)
    Z = np.concatenate([tgt[t - j] for j in range(l)], axis=1)
    return Y, X, Z


def job_name(h: int, null: bool) -> str:
    return f"h{h}{'_null' if null else ''}"


def fit_one(h: int, null: bool, device: str, epochs: int = EPOCHS, seed: int = 0) -> Path:
    from atempo import ATEMPO

    out = RESULTS / f"{job_name(h, null)}.npz"
    if out.exists():
        return out
    Ys, Xs, Zs = [], [], []
    for name, s in load().items():
        src, tgt = s["rel"].astype(np.float64), s["vel"].astype(np.float64)
        if null:
            src = np.roll(src, NULL_SHIFT, axis=0)
        Y, X, Z = build_rows(src, tgt, h)
        Ys.append(Y); Xs.append(X); Zs.append(Z)
    Y, X, Z = np.concatenate(Ys), np.concatenate(Xs), np.concatenate(Zs)
    t0 = time.time()
    model = ATEMPO(epochs=epochs, seed=seed, device=device)
    model.fit(Y, X, Z, k=K, l=L)
    fit_min = (time.time() - t0) / 60
    M = np.array([[model.estimate(k=kk, l=ll) for ll in range(1, L + 1)] for kk in range(1, K + 1)])
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(out, M=M, h=h, null=null, n_rows=len(Y), fit_min=fit_min, epochs=epochs, K=K, L=L)
    print(f"{out.name:14s} rows={len(Y)} fit {fit_min:.1f} min [{device}]", flush=True)
    return out


_DEVICE = None


def _init(queue):
    global _DEVICE
    _DEVICE = queue.get()


def _worker(job):
    try:
        fit_one(*job, _DEVICE)
    except Exception as e:
        print(f"FAILED {job_name(*job)} on {_DEVICE}: {e!r}", flush=True)


def main():
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    jobs = [(h, nl) for h in HORIZONS for nl in (False, True) if not (RESULTS / f"{job_name(h, nl)}.npz").exists()]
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
