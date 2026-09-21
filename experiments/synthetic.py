"""Synthetic-system experiments for the paper, one driver.

Stages (run in this order; each is resumable and skips finished work):

  bench        TE(k, l) matrices for every estimator on the 7 stationary systems
               (5 seeds), then the accuracy / lag-detection tables.
                 -> results/bench/                    (notebook sections 1, 2, 4.1)
  timevarying  per-window lag detection on switch / drift / null (1000-sample windows)
                 -> results/timevarying/              (section 2)
  windows      detection against window length on the three moving-lag systems,
               every estimator (baselines re-fitted per window; ATEMPO fitted once)
                 -> results/window_breakdown/, results/window_breakdown_lags/   (sections 3, 4)
  forecast     forecast from the detected lags of `windows` on independent realisations
                 -> results/tv_forecast_fromlags/     (sections 3.1, 6)
  compute      one amortised fit vs one fit per lag, wall-clock and error
                 -> results/compute_comparison/       (section 4.2)
  all          everything above.

    python experiments/synthetic.py bench --gpus 0 1 2 3
    python experiments/synthetic.py all   --gpus 0 1 2 3

Estimators (method strings in the result files): ATEMPO, "ATEMPO lag only" (no time
conditioning), "ATEMPO lag only (per-window)", TENDE, NPEET, MINE, CCMI, NJEE, PCMI,
Liang-Kleeman (liang), DTW.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STATIONARY = ["flat_linear", "flat_joint", "lag_linear_m3_d4", "lag_nonlin_m3_d4",
              "lag_multisource", "lag_sq_m20", "lag_vol_m20"]
TV_SYSTEMS = ["switch", "drift", "null"]
WINDOW_SYSTEMS = ["switch", "switch_sq", "switch_sq_wk"]
WINDOW_METHODS = ["npeet", "mine", "ccmi", "njee", "liang", "pcmi", "dtw",
                  "TENDE", "ATEMPO lag only (per-window)", "ATEMPO lag only", "ATEMPO"]


def slug(m: str) -> str:
    """file-name-safe form of a method string: 'ATEMPO lag only (per-window)' -> 'atempo-lag-only-per-window'"""
    return re.sub(r"[^a-z0-9]+", "-", m.lower()).strip("-")


def run(cmd: list[str], gpu: int | None = None, log: str | None = None) -> None:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print("$", " ".join(cmd), flush=True)
    if log:
        with open(log, "a") as f:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def stage_bench(a):
    gpus = " ".join(map(str, a.gpus))
    # arms: `fixed` is TENDE (one fit per cell, K=6 only); `amortized` and `timeaxis` are the two ATEMPO arms;
    # the K=30 mean-blind systems are run at max_k 30 so their delay is inside the grid.
    for systems, max_k in ((STATIONARY[:5], 6), (STATIONARY[5:], 30)):
        for arm in ("amortized", "timeaxis", "baselines", "baselines2") + (("fixed",) if max_k == 6 else ()):
            run([PY, "-u", "experiments/run_benchmark.py", "--arms", arm, "--systems", *systems,
                 "--seeds", "5", "--max-k", str(max_k), "--max-l", "3", "--samples", "10000", "--epochs", "500",
                 "--gpus", *gpus.split(), "--out", "results/bench"])
    run([PY, "experiments/analyze.py", "--bench", "results/bench"])


def stage_timevarying(a):
    for m in ["ATEMPO", "ATEMPO lag only (per-window)", "TENDE", "npeet", "mine", "ccmi", "njee", "liang", "pcmi"]:
        run([PY, "-u", "experiments/timevarying_baselines.py", "--systems", *TV_SYSTEMS, "--methods", m,
             "--n-windows", "8", "--max-k", "8", "--max-l", "3", "--tag", f"_{slug(m)}", "--out", "results/timevarying"],
            gpu=a.gpus[0])


def stage_windows(a):
    # one process per (system, method); ATEMPO arms carry --timeaxis / --pooled as in the original launches
    jobs = [(s, m) for s in WINDOW_SYSTEMS for m in WINDOW_METHODS]
    for i, (s, m) in enumerate(jobs):
        extra = ["--timeaxis"] if m == "ATEMPO" else (["--pooled"] if m == "ATEMPO lag only" else [])
        run([PY, "-u", "experiments/window_breakdown.py", "--system", s, "--methods", m, "--windows", "8", "16", "32", "64",
             "--max-k", "8", "--max-l", "3", *extra, "--tag", f"_{s}_{slug(m)}", "--out", "results/window_breakdown"],
            gpu=a.gpus[i % len(a.gpus)])


def stage_forecast(a):
    run([PY, "-u", "experiments/tv_forecast_from_lags.py", "--systems", *WINDOW_SYSTEMS, "--seeds", "3",
         "--out", "results/tv_forecast_fromlags"])


def stage_compute(a):
    run([PY, "-u", "experiments/compute_comparison.py"], gpu=a.gpus[0])


STAGES = {"bench": stage_bench, "timevarying": stage_timevarying, "windows": stage_windows,
          "forecast": stage_forecast, "compute": stage_compute}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES) + ["all"])
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    a = p.parse_args()
    for name in (list(STAGES) if a.stage == "all" else [a.stage]):
        print(f"\n===== synthetic: {name} =====", flush=True)
        STAGES[name](a)


if __name__ == "__main__":
    main()
