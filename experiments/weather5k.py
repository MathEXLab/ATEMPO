"""WEATHER-5K experiments for the paper, one driver.

Pipeline (resumable; every stage skips finished pairs / runs):

  build       cache the 300-station subsample and the all-station array
                -> results/weather5k/stations_300.npz, stations_all.npz
  te          ATEMPO TE(k, l, t) for the 25 ordered variable pairs, one fit per pair
              (K=336 h, L=24 h, seasonal positions)         -> results/weather5k/te_h256/
  baselines   lag profiles for PCMI, Liang-Kleeman, DTW (full 336-lag grid), and for
              NPEET, CCMI, NJEE on the designed 67-lag grid    -> results/weather5k/baselines/
  baselines_full  NPEET, CCMI, NJEE on all 336 lags (hours)  -> results/weather5k/baselines_full/
  matched     TENDE (per cell, 67-lag grid) and MINE on the same pooled data  -> results/weather5k/matched/
  ridge       ridge selection driver: every lag set, MAE (results/weather5k/ridge/), then the
              MSE re-scoring of all sets incl. 48 lags   -> results/weather5k/ridge/panel_c_scores.csv
              and the band ablation of ATEMPO's own set    -> results/weather5k/ridge/band_ablation.csv
  itransformer  the deep forecaster: Default / Random / every selector at 120 and 240 features,
              seeds 2021-2023 (ATEMPO and CCMI also 2024-2025), ATEMPO at 120 features with the boundary
              band refilled, plus the all-station default and ATEMPO runs
                -> WEATHER-5K/checkpoints/*/metric.csv, results/weather5k/logs/itrans_*.log
  all         everything above.

    python experiments/weather5k.py all --gpus 0 1 2 3

Requires WEATHER-5K/ (the benchmark repo and data) next to this repo's root.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
W5K = ROOT / "WEATHER-5K"

SELECTED_ARMS = ["atempo", "ccmi", "njee", "npeet", "pcmi", "mine", "random"]      # + default (recent), liang/dtw at 48 lags
SEEDS_3 = [2021, 2022, 2023]
SEEDS_5 = SEEDS_3 + [2024, 2025]


def run(cmd, gpu=None, cwd=ROOT, env_extra=None):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if env_extra:
        env.update(env_extra)
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True)


def shards(a, script, base, out):
    n = len(a.gpus)
    procs = []
    for i, gpu in enumerate(a.gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [PY, "-u", script, *base, "--shard", f"{i}/{n}", "--out", out]
        print("$", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env))
    for p_ in procs:
        p_.wait()
        if p_.returncode:
            raise SystemExit(f"shard failed with code {p_.returncode}")


def stage_build(a):
    run([PY, "-u", "experiments/w5k_build.py", "--stations", "300"])
    run([PY, "-u", "experiments/w5k_build.py", "--stations", "5672", "--tag", "all"])


def stage_te(a):
    shards(a, "experiments/w5k_te.py", ["--max-k", "336", "--max-l", "24", "--epochs", "300", "--n-samples", "16000", "--time-axis", "doy"], "results/weather5k/te_h256")
    # the smaller network used for the boundary-ramp diagnostic (notebook 7.6)
    shards(a, "experiments/w5k_te.py", ["--max-k", "336", "--max-l", "24", "--epochs", "150", "--hidden", "128", "--n-samples", "16000", "--time-axis", "doy"], "results/weather5k/te_h128")


def stage_baselines(a):
    run([PY, "-u", "experiments/w5k_baselines_sweep.py", "--methods", "liang", "pcmi", "dtw", "--out", "results/weather5k/baselines"])
    for i, m in enumerate(("npeet", "ccmi", "njee")):
        run([PY, "-u", "experiments/w5k_baselines_sweep.py", "--methods", m, "--out", "results/weather5k/baselines"], gpu=a.gpus[i % len(a.gpus)])


def stage_baselines_full(a):
    for i, m in enumerate(("ccmi", "njee", "npeet")):
        run([PY, "-u", "experiments/w5k_baselines_sweep.py", "--methods", m, "--full-grid", "--out", "results/weather5k/baselines_full"], gpu=a.gpus[i % len(a.gpus)])


def stage_matched(a):
    shards(a, "experiments/w5k_matched.py", ["--method", "mine"], "results/weather5k/matched")
    shards(a, "experiments/w5k_matched.py", ["--method", "tende", "--epochs", "120"], "results/weather5k/matched")


def stage_ridge(a):
    run([PY, "-u", "experiments/w5k_final.py", "--out", "results/weather5k/ridge"])
    run([PY, "-u", "experiments/w5k_rescore_mse.py"])
    run([PY, "-u", "experiments/w5k_band_ablation.py"])                                  # which of ATEMPO's lags do the work


LOGS = "results/weather5k/logs"
ARM_SH = "experiments/w5k_itrans_arm.sh"      # lag sets per selector live there; logs go to results/weather5k/logs/itrans_*.log (read by the notebook)


def stage_itransformer(a):
    jobs = []
    for nf in ("24", "48"):
        jobs += [("recent" + nf, s) for s in SEEDS_3] + [("random" + nf, s) for s in SEEDS_3]
        jobs += [("atempo" + nf, s) for s in SEEDS_5] + [("ccmi" + nf, s) for s in SEEDS_5]
        if nf == "24":
            jobs += [("atempo24nb", s) for s in SEEDS_5]      # ATEMPO top-24 with the boundary band refilled (band ablation)
        jobs += [(m + nf, s) for m in ("njee", "npeet", "pcmi", "mine") for s in SEEDS_3]
    jobs += [("liang48", s) for s in SEEDS_3] + [("dtw48", s) for s in SEEDS_3]
    # one queue per GPU, arms taken round-robin
    queues = {g: jobs[i::len(a.gpus)] for i, g in enumerate(a.gpus)}
    procs = []
    (ROOT / LOGS).mkdir(parents=True, exist_ok=True)
    for g, q in queues.items():
        script = " ; ".join(f"ARM={arm} SEED={seed} GPU={g} bash {ARM_SH} >> {LOGS}/itrans_gpu{g}.log 2>&1" for arm, seed in q)
        procs.append(subprocess.Popen(["bash", "-c", script], cwd=ROOT))
    for p_ in procs:
        p_.wait()
    # all 5,672 stations: the benchmark default and the ATEMPO lags selected on the 300-station subset
    for arm in ("recent48", "atempo48"):
        run(["bash", "-c", f"ARM={arm} SEED=2021 GPU={a.gpus[0]} STATIONS=all bash {ARM_SH} >> {LOGS}/itrans_allstn.log 2>&1"])


STAGES = {"build": stage_build, "te": stage_te, "baselines": stage_baselines, "baselines_full": stage_baselines_full,
          "matched": stage_matched, "ridge": stage_ridge, "itransformer": stage_itransformer}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES) + ["all"])
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    a = p.parse_args()
    if not W5K.exists():
        raise SystemExit(f"{W5K} not found: clone the WEATHER-5K benchmark repo and data there first")
    for name in (list(STAGES) if a.stage == "all" else [a.stage]):
        print(f"\n===== weather5k: {name} =====", flush=True)
        STAGES[name](a)


if __name__ == "__main__":
    main()
