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
  extensions  architecture extensions: DLinear on the full 18-arm x 3-seed grid (same lag sets and
              recipe as the iTransformer arms), iTransformer on the contiguous 336 h window
              (3 seeds, 300 stations) and that same window on all stations
                -> WEATHER-5K/checkpoints/*/metric.csv, results/weather5k/logs/ext_*.log
  extensions2 the model-family table: the same lag sets presented two ways (gathered rows vs a
              contiguous 336 h window with the unselected hours zeroed, MODE=mask) to iTransformer,
              Pyraformer and PatchTST, each also on the full 336 h window, plus zero-shot Chronos-2
              (experiments/w5k_chronos.py). Expensive models (Pyraformer, PatchTST on 336 h) run
              one seed; the cheap ones three.      -> checkpoints/*/metric.csv, logs/ext2_*.log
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


def stage_extensions(a):
    """DLinear grid + iTransformer on the full 336 h window. Jobs are packed greedily onto the GPUs by
    expected duration (hours, measured: an arm is ~1 h loader-bound, the 336 h window ~1.3x, all stations ~5 h)."""
    grid = ["recent24", "recent48", "random24", "random48", "atempo24", "atempo48", "ccmi24", "ccmi48", "njee24", "njee48",
            "npeet24", "npeet48", "pcmi24", "pcmi48", "mine24", "mine48", "liang48", "dtw48"]
    jobs = [("iTransformer", "recent336", 2021, "all", 5.0)]
    jobs += [("iTransformer", "recent336", s, "300", 1.3) for s in SEEDS_3]
    jobs += [("DLinear", arm, s, "300", 1.0) for arm in grid for s in SEEDS_3]
    load = {g: 0.0 for g in a.gpus}
    queues = {g: [] for g in a.gpus}
    for job in sorted(jobs, key=lambda j: -j[-1]):          # longest first onto the least-loaded GPU
        g = min(load, key=load.get)
        queues[g].append(job); load[g] += job[-1]
    (ROOT / LOGS).mkdir(parents=True, exist_ok=True)
    for g, q in queues.items():
        print(f"gpu {g}: {len(q)} jobs, ~{load[g]:.0f} h", flush=True)
    procs = []
    for g, q in queues.items():
        script = " ; ".join(f"MODEL={m} ARM={arm} SEED={seed} STATIONS={st} GPU={g} bash {ARM_SH} >> {LOGS}/ext_gpu{g}.log 2>&1"
                            for m, arm, seed, st, _ in q)
        procs.append(subprocess.Popen(["bash", "-c", script], cwd=ROOT))
    for p_ in procs:
        p_.wait()


def _pack(jobs, gpus):
    """greedy longest-first packing of (cmd, hours) onto gpus -> {gpu: [cmd, ...]}"""
    load = {g: 0.0 for g in gpus}; queues = {g: [] for g in gpus}
    for cmd, h in sorted(jobs, key=lambda j: -j[1]):
        g = min(load, key=load.get); queues[g].append(cmd); load[g] += h
    for g in gpus:
        print(f"gpu {g}: {len(queues[g])} jobs, ~{load[g]:.0f} h", flush=True)
    return queues


def stage_extensions2(a):
    core = ["recent48", "random48", "atempo48", "ccmi48"]
    def arm(model, name, seed, mode="gather", hours=1.0):
        return (f"MODEL={model} ARM={name} MODE={mode} SEED={seed} GPU={{g}} bash {ARM_SH}", hours)
    jobs = []
    # measured on a shared RTX 4090: iTransformer ~1 h (loader-bound), PatchTST on 48 gathered lags
    # ~1.5 h, PatchTST on 336 h ~5 h (0.2 s/it), Pyraformer on 48 lags ~5 h (0.28 s/it), on 336 h ~15 h (0.7 s/it)
    jobs += [arm("iTransformer", n, s, "mask", 1.3) for n in core for s in SEEDS_3]
    jobs += [arm("PatchTST", n, s, "gather", 1.5) for n in core for s in SEEDS_3]
    jobs += [arm("PatchTST", n, 2021, "mask", 5.0) for n in core]
    jobs += [arm("PatchTST", "recent336", 2021, "gather", 5.0)]
    jobs += [arm("Pyraformer", n, 2021, "gather", 5.0) for n in ("random48", "ccmi48")]   # atempo48/recent48 exist
    jobs += [arm("Pyraformer", n, 2021, "mask", 15.0) for n in core]
    jobs += [arm("Pyraformer", "recent336", 2021, "gather", 15.0)]
    chronos = f"{PY} -u experiments/w5k_chronos.py --gpu {{g}}"
    jobs += [(f"{chronos} --arm recent336", 2.0), (f"{chronos} --arm recent48", 2.0)]
    jobs += [(f"{chronos} --arm {n} --mode mask", 2.0) for n in ("random48", "atempo48", "ccmi48")]
    queues = _pack(jobs, a.gpus)
    (ROOT / LOGS).mkdir(parents=True, exist_ok=True)
    procs = []
    for g, q in queues.items():
        script = " ; ".join(c.format(g=g) + f" >> {LOGS}/ext2_gpu{g}.log 2>&1" for c in q)
        procs.append(subprocess.Popen(["bash", "-c", script], cwd=ROOT))
    for p_ in procs:
        p_.wait()


STAGES = {"build": stage_build, "te": stage_te, "baselines": stage_baselines, "baselines_full": stage_baselines_full,
          "matched": stage_matched, "ridge": stage_ridge, "itransformer": stage_itransformer,
          "extensions": stage_extensions, "extensions2": stage_extensions2}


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
