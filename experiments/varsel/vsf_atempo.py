"""Pairwise ATEMPO (published model, unchanged) for every target x candidate on Traffic and Electricity, fast setting:
X = the candidate's W lags as ONE block (k = 1), Z = the target's own W lags as one block (l = 1), so TE = I(y_{t+1};
x_{t..t-W+1} | y_{t..t-W+1}) from a two-task fit. Fitted on the training part only. Resumable; results go into one
small CSV row per fit. Nulls: NULLS candidates per target circularly shifted.

    uv run python experiments/varsel/vsf_atempo.py --gpus 0 1 2 3 --per-gpu 3
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import vsf_common as c

EPOCHS = 150
NULLS = 3
SHIFT = 24 * 7 * 3 + 5


def rows(D, ds, t, s, null=False):
    ntr = c.n_train(len(D), ds); x = np.asarray(D[:, s], dtype=np.float64); y = np.asarray(D[:, t], dtype=np.float64)
    if null:
        x = np.roll(x, SHIFT)
    idx = np.arange(c.W - 1, ntr - c.H)
    return y[idx + c.H][:, None], np.stack([x[idx - j] for j in range(c.W)], 1), np.stack([y[idx - j] for j in range(c.W)], 1)


def out_path(ds, t):
    return c.RESULTS / ds / f"t{t}.csv"


def done_set(ds, t):
    f = out_path(ds, t)
    if not f.exists():
        return set()
    return {(int(a), b.strip()) for a, b, *_ in (line.split(",") for line in f.read_text().splitlines()[1:] if line)}


def fit_batch(job, device):
    """job = (ds, t, [ (s, null), ... ]) -> appends one line per fit to the target's CSV (one writer per target)."""
    from atempo import ATEMPO
    ds, t, items = job
    D = c.load(ds); f = out_path(ds, t); f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text("src,null,te,fit_sec\n")
    for s, null in items:
        Y, X, Z = rows(D, ds, t, s, null)
        t0 = time.time()
        m = ATEMPO(epochs=EPOCHS, seed=0, device=device).fit(Y, X, Z, k=1, l=1)
        te = m.estimate(k=1, l=1)
        with open(f, "a") as fh:
            fh.write(f"{s},{'null' if null else 'real'},{te:.6f},{time.time() - t0:.1f}\n")


_DEV = None
def _init(q):
    global _DEV; _DEV = q.get()
def _work(job):
    try:
        fit_batch(job, _DEV); return f"{job[0]} t{job[1]}: {len(job[2])} fits done"
    except Exception as e:
        return f"FAILED {job[0]} t{job[1]} on {_DEV}: {e!r}"


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(); ap.add_argument("--gpus", type=int, nargs="+", default=[0]); ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--datasets", nargs="+", default=["traffic", "electricity"]); ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--then-eval", action="store_true", help="run vsf_eval.py when all fits are done")
    a = ap.parse_args()
    per_target = []
    for ds in a.datasets:
        for t in c.targets(ds):
            done = done_set(ds, t)
            todo = [(s, False) for s in c.candidates(ds, t)] + [(s, True) for s in c.corr_order(c.load(ds), t, ds)[:NULLS]]
            todo = [(s, n) for s, n in todo if (s, "null" if n else "real") not in done]
            per_target.append([(ds, t, todo[i:i + a.chunk]) for i in range(0, len(todo), a.chunk)])
    jobs = []                                   # round-robin over targets, so chunks of one target rarely overlap
    while any(per_target):
        for lst in per_target:
            if lst:
                jobs.append(lst.pop(0))
    devs = [f"cuda:{g}" for g in a.gpus for _ in range(a.per_gpu)]
    print(f"{sum(len(j[2]) for j in jobs)} fits in {len(jobs)} chunks on {devs}", flush=True)
    ctx = mp.get_context("spawn"); q = ctx.Manager().Queue()
    for d in devs: q.put(d)
    with ctx.Pool(len(devs), initializer=_init, initargs=(q,)) as pool:
        for msg in pool.imap_unordered(_work, jobs, chunksize=1):
            print(msg, flush=True)
    print("done", flush=True)
    if a.then_eval:
        import subprocess
        with open(c.RESULTS / "eval.log", "w") as log:
            subprocess.run([sys.executable, str(HERE / "vsf_eval.py")], stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        print("eval finished", flush=True)


if __name__ == "__main__":
    main()
