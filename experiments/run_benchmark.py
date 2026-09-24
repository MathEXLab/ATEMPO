"""Run the TE-matrix benchmark: every method, every system, one output tree.

Each method produces the SAME object — the K x L matrix TE(k, l) in both
directions — so they can be compared on accuracy, on the structure they
recover, and on cost. They differ only in how the matrix is produced:

    amortized   ONE fit per direction        (ours)
    fixed       K x L fits per direction     (the published method; ablation)
    baselines   K x L plug-in estimates      (var, npeet, liang, pcmi, dtw)

Work is sharded one job per (arm, system, seed) and spread over whichever
GPUs are free right now, so it behaves on a shared machine: it claims only
cards with enough free memory, refills as jobs finish, and skips shards whose
output already exists (so it resumes after any interruption).

    # everything: 3 arms x 8 systems x 5 seeds
    python experiments/run_benchmark.py --out results/synthetic/bench

    # just our method and the baselines (skip the expensive ablation)
    python experiments/run_benchmark.py --arms amortized baselines --out results/synthetic/bench

    # see the plan without running it
    python experiments/run_benchmark.py --dry-run

Cost note: `fixed` retrains for every cell in both directions (2*K*L fits),
so it is ~K*L times more expensive than `amortized` — at K=6, L=3 that is
~3.5 GPU-hours per system-seed versus ~12 minutes.

Then: python experiments/analyze.py --bench results/synthetic/bench
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
PYTHON = REPO / ".venv/bin/python"

from atempo_datasets import SYSTEMS  # noqa: E402

ARMS = {
    "amortized": ["ATEMPO lag only"],
    "fixed": ["TENDE"],
    # `agm` was dropped from this arm: it performs too badly to be worth the
    # compute (4.2 min/shard at K=6, and it returns NaN outright on every K=30
    # long-delay system). Past agm matrices are still in results/synthetic/bench.
    # `liang` is not a TE estimate at all (a rate) and `pcmi` is a lower bound;
    # see NOT_TE_ESTIMAND in atempo/baselines.py. analyze.py keeps liang out of
    # the accuracy tables and compares both on lag recovery and cost.
    "baselines": ["npeet", "liang", "pcmi", "dtw"],
    # added later: the wider field from atempo/baselines.py. Kept as its own arm
    # so it can be run WITHOUT redoing `fixed`, which is 95% of the bench cost
    # (214.6 min per system-seed at K=6, against 0.4-0.9 min for these).
    "baselines2": ["mine", "ccmi", "njee"],
    # `dtw` was added to the `baselines` list after that arm had already been
    # run, and shards are skipped when matrices.json exists -- so re-running
    # `baselines` would skip every shard and add nothing. It gets its own arm so
    # it writes new dtw__* directories instead of overwriting a completed sweep.
    # analyze.py globs */matrices.json and reads the method from inside, so the
    # new shards are picked up without further change.
    "dtw": ["dtw"],
    "timeaxis": ["ATEMPO"],
}


def free_gpus(min_free_mb: int, allowed: list[int] | None) -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"], text=True, timeout=30)
    except Exception as exc:
        print(f"  [warn] nvidia-smi failed ({exc}); no GPUs claimed")
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, mb = (p.strip() for p in line.split(","))
        if int(mb) >= min_free_mb and (allowed is None or int(idx) in allowed):
            gpus.append(int(idx))
    return gpus


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-k", type=int, default=6)
    p.add_argument("--max-l", type=int, default=3)
    p.add_argument("--samples", type=int, default=10_000)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--gpus", type=int, nargs="+", default=None,
                   help="restrict to these GPU indices (default: any free one)")
    p.add_argument("--min-free-mb", type=int, default=4000)
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/synthetic/bench"))
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "config.json", "w") as f:
        json.dump({k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items()}, f, indent=2)

    jobs = []
    for arm, system, seed in itertools.product(args.arms, args.systems, range(args.seeds)):
        d = args.out / f"{arm}__{system}__seed{seed}"
        jobs.append(dict(arm=arm, system=system, seed=seed, out=d,
                         marker=d / "matrices.json"))
    pending = [j for j in jobs if not j["marker"].exists()]
    print(f"{len(jobs)} shards = {len(args.arms)} arms x {len(args.systems)} systems "
          f"x {args.seeds} seeds;  {len(jobs)-len(pending)} done, {len(pending)} to run")
    for arm in args.arms:
        print(f"    {arm:11s} -> {' '.join(ARMS[arm])}")

    def cmd(job):
        return [str(PYTHON), "-u", str(REPO / "experiments/_shard.py"),
                "--system", job["system"], "--methods", *ARMS[job["arm"]],
                "--seed", str(job["seed"]), "--max-k", str(args.max_k),
                "--max-l", str(args.max_l), "--samples", str(args.samples),
                "--epochs", str(args.epochs), "--out", str(job["out"])]

    if args.dry_run:
        for j in pending:
            print("  ", " ".join(cmd(j)))
        return

    running, t0 = [], time.time()
    while pending or running:
        for entry in list(running):
            job, gpu, proc, log = entry
            if proc.poll() is not None:
                log.close()
                running.remove(entry)
                st = "ok" if proc.returncode == 0 else f"FAILED({proc.returncode})"
                print(f"[{(time.time()-t0)/60:6.1f}m] done  {job['arm']}/{job['system']}"
                      f"/seed{job['seed']} gpu{gpu}: {st}", flush=True)
        if pending:
            busy = {g for _, g, _, _ in running}
            for gpu in free_gpus(args.min_free_mb, args.gpus):
                if gpu in busy or not pending:
                    continue
                job = pending.pop(0)
                job["out"].mkdir(parents=True, exist_ok=True)
                log = open(job["out"] / "shard.log", "w")
                proc = subprocess.Popen(
                    cmd(job), stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO),
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                         "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
                running.append((job, gpu, proc, log))
                busy.add(gpu)
                print(f"[{(time.time()-t0)/60:6.1f}m] start {job['arm']}/{job['system']}"
                      f"/seed{job['seed']} on gpu{gpu} ({len(pending)} queued)", flush=True)
        if pending or running:
            time.sleep(args.poll_seconds)

    print(f"\nall shards finished in {(time.time()-t0)/60:.0f}m")
    print(f"now run:  {PYTHON} experiments/analyze.py --bench {args.out}")


if __name__ == "__main__":
    main()
