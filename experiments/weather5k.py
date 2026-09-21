"""WEATHER-5K experiments for the paper, one driver.

Pipeline (resumable; every stage skips finished pairs / runs):

  build       cache the 300-station subsample and the all-station array
                -> results/w5k/stations_300.npz, stations_all.npz
  te          ATEMPO TE(k, l, t) for the 25 ordered variable pairs, one fit per pair
              (K=336 h, L=24 h, seasonal positions)         -> results/w5k/te/
  baselines   lag profiles for PCMI, Liang-Kleeman, DTW (full 336-lag grid), and for
              NPEET, CCMI, NJEE on the designed 67-lag grid    -> results/w5k/baselines_sweep/
  baselines_full  NPEET, CCMI, NJEE on all 336 lags (hours)  -> results/w5k/baselines_full/
  matched     TENDE (per cell, 67-lag grid) and MINE on the same pooled data  -> results/w5k/matched/
  ridge       ridge selection driver: every lag set, MAE (results/w5k/final/ and final_bl/), then the
              MSE re-scoring of all sets incl. 48 lags   -> results/w5k/final/panel_c_scores.csv
  transfer    ridge on all 5,672 stations with the 300-station lags  -> results/w5k/final/allstation_ridge.csv
  itransformer  the deep forecaster: Default / Random / every selector at 120 and 240 features,
              seeds 2021-2023 (ATEMPO and CCMI also 2024-2025), plus the all-station default and ATEMPO runs
                -> WEATHER-5K/checkpoints/*/metric.csv, logs/itrans_*.log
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
    shards(a, "experiments/w5k_te.py", ["--max-k", "336", "--max-l", "24", "--epochs", "300", "--n-samples", "16000", "--time-axis", "doy"], "results/w5k/te")
    # the smaller network used for the boundary-ramp diagnostic (notebook 7.6)
    shards(a, "experiments/w5k_te.py", ["--max-k", "336", "--max-l", "24", "--epochs", "150", "--hidden", "128", "--n-samples", "16000", "--time-axis", "doy"], "results/w5k/te_h128_e150")


def stage_baselines(a):
    run([PY, "-u", "experiments/w5k_baselines_sweep.py", "--methods", "liang", "pcmi", "dtw", "--out", "results/w5k/baselines_sweep"])
    for i, m in enumerate(("npeet", "ccmi", "njee")):
        run([PY, "-u", "experiments/w5k_baselines_sweep.py", "--methods", m, "--out", "results/w5k/baselines_sweep"], gpu=a.gpus[i % len(a.gpus)])


def stage_baselines_full(a):
    for i, m in enumerate(("ccmi", "njee", "npeet")):
        run([PY, "-u", "experiments/w5k_baselines_sweep.py", "--methods", m, "--full-grid", "--out", "results/w5k/baselines_full"], gpu=a.gpus[i % len(a.gpus)])


def stage_matched(a):
    shards(a, "experiments/w5k_matched.py", ["--method", "mine"], "results/w5k/matched")
    shards(a, "experiments/w5k_matched.py", ["--method", "tende", "--epochs", "120"], "results/w5k/matched")


def stage_ridge(a):
    run([PY, "-u", "experiments/w5k_final.py", "--out", "results/w5k/final"])
    run([PY, "-u", "experiments/w5k_final.py", "--out", "results/w5k/final_bl"])          # includes every baseline selector
    run([PY, "-u", "experiments/w5k_rescore_mse.py"])


def stage_transfer(a):
    run([PY, "-u", "experiments/w5k_allstation_ridge.py"])


ARM_SH = "experiments/w5k_itrans_arm.sh"      # lag sets per selector live there; logs go to logs/itrans_*.log (read by the notebook)


def stage_itransformer(a):
    jobs = []
    for nf in ("24", "48"):
        jobs += [("recent" + nf, s) for s in SEEDS_3] + [("random" + nf, s) for s in SEEDS_3]
        jobs += [("atempo" + nf, s) for s in SEEDS_5] + [("ccmi" + nf, s) for s in SEEDS_5]
        jobs += [(m + nf, s) for m in ("njee", "npeet", "pcmi", "mine") for s in SEEDS_3]
    jobs += [("liang48", s) for s in SEEDS_3] + [("dtw48", s) for s in SEEDS_3]
    # one queue per GPU, arms taken round-robin
    queues = {g: jobs[i::len(a.gpus)] for i, g in enumerate(a.gpus)}
    procs = []
    for g, q in queues.items():
        (ROOT / "logs").mkdir(exist_ok=True)
        script = " ; ".join(f"ARM={arm} SEED={seed} GPU={g} bash {ARM_SH} >> logs/itrans_gpu{g}.log 2>&1" for arm, seed in q)
        procs.append(subprocess.Popen(["bash", "-c", script], cwd=ROOT))
    for p_ in procs:
        p_.wait()
    # all 5,672 stations: the benchmark default and the ATEMPO lags selected on the 300-station subset
    for arm in ("recent48", "atempo48"):
        run(["bash", "-c", f"ARM={arm} SEED=2021 GPU={a.gpus[0]} STATIONS=all bash {ARM_SH} >> logs/itrans_allstn.log 2>&1"])


STAGES = {"build": stage_build, "te": stage_te, "baselines": stage_baselines, "baselines_full": stage_baselines_full,
          "matched": stage_matched, "ridge": stage_ridge, "transfer": stage_transfer, "itransformer": stage_itransformer}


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
