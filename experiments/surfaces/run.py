"""Scheduler: run the inventory on the GPUs, `per_gpu` jobs per card, resumable.

    uv run python -m experiments.surfaces.run --phases tv e1 --gpus 0 1 2 3 --per-gpu 2
    uv run python -m experiments.surfaces.run --phases tv --dry-run
    uv run python -m experiments.surfaces.run --worker job.json        # one job (internal)

Logs: results/surfaces/logs/<phase>__<system>__s<seed>__<arm>.log
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.surfaces import inventory as INV   # noqa: E402


def _log_name(job):
    tail = job.get("arm") or job.get("method")
    if job.get("prefix_end"):
        tail = f"{tail}_prefix{job['prefix_end']}" + ("_phase" if job.get("phase_period") else "")
    return f"{job['phase']}__{job['system'].replace(':', '-')}__n{job['n']}__s{job['seed']}__{tail}.log"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phases", nargs="+", default=["tv"], choices=list(INV.PHASES))
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--per-gpu", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="run only the first N pending jobs")
    p.add_argument("--worker", type=Path, default=None, help="internal: run the single job in this json")
    a = p.parse_args()

    if a.worker:
        from experiments.surfaces.harness import run_job
        job = json.loads(a.worker.read_text())
        t0 = time.time()
        run_job(job)
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
        return

    jobs = INV.jobs_for(a.phases)
    pending = [j for j in jobs if not INV.is_done(j)]
    if a.limit:
        pending = pending[:a.limit]
    print(f"{len(jobs)} jobs in {a.phases}; {len(jobs) - len(pending)} done, {len(pending)} pending", flush=True)
    if a.dry_run:
        for j in pending[:12]:
            print("  ", {k: v for k, v in j.items() if k != "out"})
        return

    logdir = INV.RESULTS / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    slots = {g: [] for g in a.gpus}
    queue = list(pending)
    t_start = time.time()
    n_done = n_fail = 0
    while queue or any(slots.values()):
        for g, procs in slots.items():
            for pr in list(procs):
                if pr["p"].poll() is not None:
                    procs.remove(pr)
                    if pr["p"].returncode == 0:
                        n_done += 1
                    else:
                        n_fail += 1
                        print(f"FAILED {pr['log'].name} (code {pr['p'].returncode})", flush=True)
            while queue and len(procs) < a.per_gpu:
                job = queue.pop(0)
                out = Path(job["out"])
                out.mkdir(parents=True, exist_ok=True)
                jf = out / "job.json"
                jf.write_text(json.dumps(job, indent=2))
                log = logdir / _log_name(job)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                with open(log, "a") as lf:
                    pr = subprocess.Popen([sys.executable, "-u", "-m", "experiments.surfaces.run", "--worker",
                                           str(jf)], cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
                procs.append(dict(p=pr, log=log))
                print(f"[{(time.time() - t_start) / 60:6.1f}m] gpu{g} start {log.name}  "
                      f"({len(queue)} queued)", flush=True)
        time.sleep(5)
    print(f"all done: {n_done} ok, {n_fail} failed, {(time.time() - t_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
