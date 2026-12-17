"""MC_Maze: which neural lags carry information about hand velocity, and does it change with trial phase?

Source: the first D_EST principal components of the population rate (20 ms bins); target: hand velocity
(vx, vy). One fit conditioned on TRIAL PHASE (7 levels: pre-target, delay, reaction, move 0-200 ms,
200-400 ms, 400-700 ms, after 700 ms) returns TE(k, l | phase) for k = 1..K bins (20..400 ms of neural
lead) from a single model; rows are sorted by phase so each phase is a contiguous window for the
estimator's `window=` readout. A second, pooled fit (no series time) is the paper's "lag only" ablation.
Each has a shifted-source null (source rolled by NULL_SHIFT bins before the windows are built).

    uv run python experiments/nlb/mcmaze_atempo.py --gpus 0 1 2 3      # 4 fits, resumable

Outputs results/mc_maze/<name>.npz with M (7, K, L) for the phase fits or (K, L) for the pooled ones.
Nothing in the package is modified.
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

DATA = ROOT / "data" / "mc_maze" / "mc_maze_20ms.npz"
RESULTS = ROOT / "results" / "mc_maze"

D_EST = 3                 # PCs given to the estimator (source dimension; K * D_EST = 60 source features)
K, L = 20, 3              # 20 bins = 400 ms of neural lead; 60 ms of the target's own past
N_PHASES = 7
N_ROWS = 60000            # stratified subsample of rows for the fit (full timeline has ~340k)
NULL_SHIFT = 5000         # bins = 100 s: breaks the coupling, keeps marginals and the phase structure
EPOCHS = 400
PHASE_NAMES = ["pre-target", "delay", "reaction", "move 0-200 ms", "move 200-400 ms", "move 400-700 ms", "after 700 ms"]


def load():
    d = np.load(DATA, allow_pickle=True)
    return {k: d[k] for k in d.files}


def build_rows(src: np.ndarray, tgt: np.ndarray, valid_src: np.ndarray, valid_tgt: np.ndarray,
               phase: np.ndarray, k: int = K, l: int = L):
    """(Y, X, Z, phase_of_row) with rows dropped if any bin of the source or target window is invalid
    or the target bin is outside a trial."""
    from atempo.data import build_te_windows

    Y, X, Z = build_te_windows(src, tgt, k=k, l=l)
    m = max(k, l)
    T = len(tgt)
    ok = phase[m:T] >= 0
    for j in range(0, m + 1):                     # every bin t-j, j = 0..m, of both streams
        ok &= valid_tgt[m - j: T - j] & valid_src[m - j: T - j]
    ph = phase[m:T]
    return Y[ok], X[ok], Z[ok], ph[ok]


def subsample(ph: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Row indices: equal share per phase (as far as each phase allows), fixed seed."""
    rng = np.random.default_rng(seed)
    per = n // N_PHASES
    idx = []
    for p in range(N_PHASES):
        rows = np.flatnonzero(ph == p)
        idx.append(rng.choice(rows, size=min(per, len(rows)), replace=False))
    return np.sort(np.concatenate(idx))


def job_name(time_cond: bool, null: bool) -> str:
    return f"{'phase' if time_cond else 'pooled'}{'_null' if null else ''}"


def fit_one(time_cond: bool, null: bool, device: str, epochs: int = EPOCHS, seed: int = 0) -> Path:
    from atempo import ATEMPO

    out = RESULTS / f"{job_name(time_cond, null)}.npz"
    if out.exists():
        return out
    d = load()
    src = d["pcs"][:, :D_EST].astype(np.float64)
    tgt = d["vel"].astype(np.float64)
    valid = d["valid"]
    phase = d["phase"].astype(int)
    valid_src = valid.copy()
    if null:
        src = np.roll(src, NULL_SHIFT, axis=0)
        valid_src = np.roll(valid, NULL_SHIFT)
    Y, X, Z, ph = build_rows(src, tgt, valid_src, valid, phase)
    keep = subsample(ph, N_ROWS, seed)
    Y, X, Z, ph = Y[keep], X[keep], Z[keep], ph[keep]
    order = np.argsort(ph, kind="stable")
    Y, X, Z, ph = Y[order], X[order], Z[order], ph[order]
    edges = np.searchsorted(ph, np.arange(N_PHASES + 1))
    ranges = [(int(edges[p]), int(edges[p + 1])) for p in range(N_PHASES)]
    ts = (ph / (N_PHASES - 1)).astype(np.float32) if time_cond else None

    t0 = time.time()
    model = ATEMPO(epochs=epochs, seed=seed, series_time=time_cond, series_scale=100.0, device=device)
    model.fit(Y, X, Z, k=K, l=L, t_series=ts)
    fit_min = (time.time() - t0) / 60

    if time_cond:
        M = np.full((N_PHASES, K, L), np.nan)
        for p, (lo, hi) in enumerate(ranges):
            for k in range(1, K + 1):
                for l in range(1, L + 1):
                    M[p, k - 1, l - 1] = model.estimate(k=k, l=l, window=(lo, hi))
    else:
        M = np.array([[model.estimate(k=k, l=l) for l in range(1, L + 1)] for k in range(1, K + 1)])
        # the pooled model evaluated on each phase's rows (expectation restricted, no conditioning)
        Mp = np.full((N_PHASES, K, L), np.nan)
        for p, (lo, hi) in enumerate(ranges):
            for k in range(1, K + 1):
                for l in range(1, L + 1):
                    Mp[p, k - 1, l - 1] = model.estimate(k=k, l=l, window=(lo, hi))
    RESULTS.mkdir(parents=True, exist_ok=True)
    extra = {} if time_cond else {"M_by_phase": Mp}
    np.savez(out, M=M, counts=np.array([hi - lo for lo, hi in ranges]), time_cond=time_cond, null=null,
             n_rows=len(Y), fit_min=fit_min, epochs=epochs, K=K, L=L, d_est=D_EST, **extra)
    print(f"{out.name:20s} rows={len(Y)} fit {fit_min:.1f} min [{device}]", flush=True)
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
    jobs = [(tc, nl) for tc in (True, False) for nl in (False, True)
            if not (RESULTS / f"{job_name(tc, nl)}.npz").exists()]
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
