"""MMTT-Bench experiments for the paper, one driver.

MMTT-Bench pairs a synthetic signal with text describing what it is about to do
(natively at lag 1). Re-aligning the streams plants a delay m; the benchmark's
three text variants plus a time-shuffled null give graded controls.

Stages (resumable):

  detect     ATEMPO on the four text conditions, planted lags 1 2 3 5, 3 seeds
               -> results/mmtt/main/                       (notebook 5.2)
  forecast   ridge forecast from the detected / planted / default / random lag
               -> results/mmtt/main/mmtt_forecast.csv, mmtt_lag_curve.csv   (5.3)
  lag46      planted lags 4 and 6 (detect + forecast)
               -> results/mmtt/lag46/                 (5.3)
  dims       embedding-dimension trade-off (PCA 8 and 16)
               -> results/mmtt/dim8/, results/mmtt/dim16/ (5.4)
  direction  shift-equivariance: forward and reverse direction
               -> results/mmtt/direction/, results/mmtt/direction_null/  (5.5)
  baselines  every estimator on correct / shuffled text, lags 1..6, 3 seeds
               -> results/mmtt/baselines/             (2.1, 5.1)
  all        everything above.

    python experiments/mmtt.py all --gpus 0 1 2 3
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
BASELINES = ["ATEMPO lag only", "ATEMPO", "TENDE", "npeet", "mine", "ccmi", "njee", "liang", "pcmi", "dtw"]


def run(cmd, gpu=None):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def stage_detect(a):
    run([PY, "-u", "experiments/mmtt-bench.py", "--detect", "--lags", "1", "2", "3", "5", "--seeds", "3", "--out", "results/mmtt/main"], gpu=a.gpus[0])


def stage_forecast(a):
    run([PY, "-u", "experiments/mmtt-bench.py", "--forecast", "--lags", "1", "2", "3", "5", "--seeds", "3", "--out", "results/mmtt/main"])


def stage_lag46(a):
    common = ["--lags", "4", "6", "--conditions", "correct", "shuffled", "--out", "results/mmtt/lag46", "--tag", "_lag46"]
    run([PY, "-u", "experiments/mmtt-bench.py", "--detect", *common], gpu=a.gpus[0])
    run([PY, "-u", "experiments/mmtt-bench.py", "--forecast", *common])


def stage_dims(a):
    for i, dim in enumerate((8, 16)):
        run([PY, "-u", "experiments/mmtt-bench.py", "--detect", "--dim", str(dim), "--conditions", "correct", "shuffled",
             "--out", f"results/mmtt/dim{dim}"], gpu=a.gpus[i % len(a.gpus)])


def stage_direction(a):
    # forward = text -> signal (as in `detect`), reverse = signal -> text. The null must permute the SOURCE in both
    # directions, so the reverse null is produced by the second call (results/mmtt/direction_null), see the notebook text.
    run([PY, "-u", "experiments/mmtt-bench.py", "--detect", "--conditions", "correct", "--out", "results/mmtt/direction"], gpu=a.gpus[0])
    run([PY, "-u", "experiments/mmtt-bench.py", "--detect", "--reverse", "--conditions", "correct", "--out", "results/mmtt/direction"], gpu=a.gpus[0])
    run([PY, "-u", "experiments/mmtt-bench.py", "--detect", "--conditions", "shuffled", "--out", "results/mmtt/direction_null"], gpu=a.gpus[0])
    run([PY, "-u", "experiments/mmtt-bench.py", "--detect", "--reverse", "--conditions", "shuffled", "--out", "results/mmtt/direction_null"], gpu=a.gpus[0])


def stage_baselines(a):
    n = len(a.gpus)
    for i, gpu in enumerate(a.gpus):
        run([PY, "-u", "experiments/mmtt_baselines.py", "--methods", *BASELINES, "--conditions", "correct", "shuffled",
             "--lags", "1", "2", "3", "4", "5", "6", "--seeds", "3", "--shard", f"{i}/{n}", "--tag", f"_g{i}",
             "--out", "results/mmtt/baselines"], gpu=gpu)


STAGES = {"detect": stage_detect, "forecast": stage_forecast, "lag46": stage_lag46, "dims": stage_dims,
          "direction": stage_direction, "baselines": stage_baselines}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES) + ["all"])
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    a = p.parse_args()
    for name in (list(STAGES) if a.stage == "all" else [a.stage]):
        print(f"\n===== mmtt: {name} =====", flush=True)
        STAGES[name](a)


if __name__ == "__main__":
    main()
