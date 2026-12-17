"""The job list, by phase. Every job is a dict; `out` is where it writes and
`out/done.json` is the completion marker.

Layout:  results/surfaces/<phase>/<system>__n<N>__s<seed>/{data.npz, meta.json,
         time/, lagonly/, time_surrogate/, prefix<end>/, bl_<method>/}
"""
from __future__ import annotations

from pathlib import Path

from . import systems as SYS

RESULTS = Path(__file__).resolve().parents[2] / "results" / "surfaces"

PAPER_TV_N = 8000
TV_EXTRA = [("drift_lin", 16000), ("drift_lin", 32000), ("drift_2to8", 16000), ("drift_sin", 16000),
            ("drift_frac", 8000), ("null_lin", 8000)]
NW_DENSE = [1, 8, 10, 12, 16, 20, 32, 64]       # 1 = fit once; 8000/nw = 1000, 800, 667, 500, 400, 250, 125
NW_PAPER = [1, 8, 16, 32, 64]
CHEAP = ["npeet", "liang", "pcmi", "dtw", "atempo_perwindow"]
NEURAL = ["mine", "ccmi", "njee"]
ARMS = ["time", "time_surrogate", "lagonly"]


def _sysdir(phase, system, n, seed):
    return RESULTS / phase / f"{system.replace(':', '-')}__n{n}__s{seed}"


def _atempo(phase, system, n, seed, K, L, epochs, arm, **extra):
    d = _sysdir(phase, system, n, seed)
    # prefix fits: the time arm keeps the `online` phase's folder name, other arms are prefixed by the arm
    sub = (arm if not extra.get("prefix_end") else
           (f"prefix{extra['prefix_end']:06d}" if arm == "time" else f"{arm}_prefix{extra['prefix_end']:06d}"))
    return dict(kind="atempo", phase=phase, system=system, n=n, seed=seed, K=K, L=L, epochs=epochs, arm=arm,
                out=str(d / sub), **extra)


def _baseline(phase, system, n, seed, K, L, method, n_windows):
    d = _sysdir(phase, system, n, seed)
    return dict(kind="baseline", phase=phase, system=system, n=n, seed=seed, K=K, L=L, method=method,
                n_windows=list(n_windows), out=str(d / f"bl_{method}"))


def phase_tv(seeds=(0, 1, 2), K=8, L=3, epochs=400):
    jobs = []
    for s in seeds:
        for name in SYS.PAPER_TV:
            jobs += [_atempo("tv", name, PAPER_TV_N, s, K, L, epochs, arm) for arm in ARMS]
        for name, n in TV_EXTRA:
            jobs += [_atempo("tv", name, n, s, K, L, epochs, arm) for arm in ARMS]
    return jobs


def phase_tv_baselines(seeds=(0, 1, 2), K=8, L=3):
    jobs = []
    for s in seeds:
        for name, n in [(p, PAPER_TV_N) for p in SYS.PAPER_TV] + TV_EXTRA:
            jobs += [_baseline("tv", name, n, s, K, L, m, NW_DENSE) for m in CHEAP]
    return jobs


def phase_tv_baselines_neural(seeds=(0,), K=8, L=3):
    return [_baseline("tv", name, PAPER_TV_N, s, K, L, m, NW_PAPER)
            for s in seeds for name in SYS.PAPER_TV for m in NEURAL]


def phase_tv_neural_fill(seeds=(0,), K=8, L=3):
    """The neural per-window baselines at the window counts the finer sweep has for every other method (10, 12, 20 ->
    800, 667, 400 samples), on the three Table-3 systems; writes nw010/nw012/nw020 next to the existing paper counts."""
    return [_baseline("tv", name, PAPER_TV_N, s, K, L, m, [10, 12, 20])
            for s in seeds for name in SYS.PAPER_TV[:3] for m in NEURAL]


def phase_online(seeds=(0, 1, 2), K=8, L=3, epochs=400, n=12000, fracs=(0.3, 0.5, 0.7), step=250, n_after=10):
    """Prefix fits for the detection-latency readout: the record is cut `j*step`
    samples after the change (j = -2, -1, 0, 1..n_after); j <= 0 are controls."""
    jobs = []
    for s in seeds:
        for fam in ("switch_f", "switchsq_f"):
            for fr in fracs:
                name = f"{fam}{fr}"
                cp = int(fr * n)
                for j in list(range(-2, 0)) + list(range(0, n_after + 1)):
                    end = cp + j * step
                    jobs.append(_atempo("online", name, n, s, K, L, epochs, "time", prefix_end=end,
                                        grid_G=16, grid_W=32))
    return jobs


def phase_e1(seeds=range(5), n=10000, K=8, L=3, epochs=500):
    return [_atempo("e1", name, n, s, K, L, epochs, arm) for s in seeds for name in SYS.E1_SYSTEMS for arm in ARMS]


def phase_e1_baselines(seeds=range(5), n=10000, K=8, L=3):
    return [_baseline("e1", name, n, s, K, L, m, [1]) for s in seeds for name in SYS.E1_SYSTEMS
            for m in CHEAP[:-1] + NEURAL]


def _reg_K(name):
    return 30 if name in ("lag_sq_m20", "lag_vol_m20") else 6


def phase_nsweep(seeds=range(5), ns=(500, 1000, 2000, 5000), L=3, epochs=500):
    return [_atempo("nsweep", f"reg:{name}", n, s, _reg_K(name), L, epochs, arm)
            for s in seeds for name in SYS.REG_STATIONARY for n in ns for arm in ARMS]


def phase_nsweep_baselines(seeds=range(5), ns=(500, 1000, 2000, 5000), L=3):
    jobs = []
    for s in seeds:
        for name in SYS.REG_STATIONARY:
            for n in ns:
                meths = CHEAP[:-1] + (NEURAL if _reg_K(name) == 6 else [])
                jobs += [_baseline("nsweep", f"reg:{name}", n, s, _reg_K(name), L, m, [1]) for m in meths]
    return jobs


FUTURE_N, FUTURE_TRAIN = 12000, 8400          # 70 / 30 chronological split
FUTURE_SYSTEMS = ["null_lin", "switch_f0.35", "switch_f0.85", "alt_p2000", "drift_lin", "switchsq_f0.35", "switchsq_f0.85"]


def phase_future(seeds=(0, 1, 2), K=8, L=3, epochs=400):
    """Comment 2 as asked: fit on the first 70 % of the record, recover the lag on the last 30 %.
    Arms: time (position axis), lagonly; for the alternating system also a phase axis
    (period 2000 samples), under which the future is inside the trained range."""
    jobs = []
    for s in seeds:
        for name in FUTURE_SYSTEMS:
            for arm in ("time", "lagonly"):
                jobs.append(_atempo("future", name, FUTURE_N, s, K, L, epochs, arm, prefix_end=FUTURE_TRAIN,
                                    grid_G=16, grid_W=28))
            if name.startswith("alt_p"):
                j = _atempo("future", name, FUTURE_N, s, K, L, epochs, "time", prefix_end=FUTURE_TRAIN,
                            grid_G=16, grid_W=28, phase_period=int(name[5:]))
                j["out"] = str(Path(j["out"]).parent / "phase")
                jobs.append(j)
    return jobs


def _tende(phase, system, n, seed, K, L, epochs, n_windows, **extra):
    d = _sysdir(phase, system, n, seed)
    sub = "bl_tende3_timeapp" if extra.get("time_append") else "bl_tende3"
    return dict(kind="tende_cells", phase=phase, system=system, n=n, seed=seed, K=K, L=L, epochs=epochs,
                method="tende3", n_windows=list(n_windows), out=str(d / sub), **extra)


def phase_tende_pub_tv(seeds=(0, 1, 2), K=8, L=3, epochs=400):
    """Published TENDE fitted once on the whole record, every cell, the paper's five time-varying systems."""
    return [_tende("tv", name, PAPER_TV_N, s, K, L, epochs, [1]) for s in seeds for name in SYS.PAPER_TV]


def phase_tende_pub_reg(seeds=range(5), n=10000, L=3, epochs=500):
    """Published TENDE on the registry systems at N = 10 000 (the paper's bench setting), K = 6 systems only."""
    return [_tende("stationary", f"reg:{name}", n, s, 6, L, epochs, [1])
            for s in seeds for name in SYS.REG_STATIONARY if _reg_K(name) == 6]


def phase_tende_pub_windows(seeds=(0,), K=8, L=3, epochs=400):
    """Published TENDE refitted per window at the paper's window counts, the three Table 3 systems."""
    return [_tende("tv", name, PAPER_TV_N, s, K, L, epochs, [8, 16, 32, 64])
            for s in seeds for name in ("switch", "switch_sq", "switch_sq_wk")]


def phase_tende_pub_e1(seeds=(0, 1, 2), n=10000, K=8, L=3, epochs=500):
    return [_tende("e1", name, n, s, K, L, epochs, [1]) for s in seeds for name in SYS.E1_SYSTEMS]


def phase_stationary_atempo(seeds=range(5), n=10000, L=3, epochs=500):
    """The matching ATEMPO arms (time, lag only, surrogate) at N = 10 000 for the registry systems, so the
    published-TENDE comparison on the registry has its ATEMPO counterpart in the same folder."""
    return [_atempo("stationary", f"reg:{name}", n, s, _reg_K(name), L, epochs, arm)
            for s in seeds for name in SYS.REG_STATIONARY for arm in ARMS]


def phase_tende_loader():
    """'TENDE with a depth-sampling dataloader' (three-slot encoding, amortised loader, one fit) beside every
    arm it is compared with: the paper's time-varying systems, the registry at N = 10 000, the E1 systems."""
    jobs = [_atempo("tv", name, PAPER_TV_N, s, 8, 3, 400, "tende_loader") for s in (0, 1, 2) for name in SYS.PAPER_TV]
    jobs += [_atempo("stationary", f"reg:{name}", 10000, s, _reg_K(name), 3, 500, "tende_loader")
             for s in range(5) for name in SYS.REG_STATIONARY]
    jobs += [_atempo("e1", name, 10000, s, 8, 3, 500, "tende_loader") for s in (0, 1, 2) for name in SYS.E1_SYSTEMS]
    return jobs


def phase_sparse(seeds=(0, 1, 2), n=10000, K=8, L=3, epochs=500):
    """Does the mask encoding matter?  A source that is exactly zero a fraction of the time, the three one-fit
    arms: ATEMPO (per-lag encoding + time), ATEMPO lag only (per-lag encoding), TENDE + dataloader (three-slot
    encoding, so a masked lag and an observed zero are the same input)."""
    return [_atempo("sparse", name, n, s, K, L, epochs, arm)
            for s in seeds for name in SYS.SPARSE_SYSTEMS for arm in ("lagonly", "tende_loader", "time")]


def phase_sparse_pub(seeds=(0,), n=10000, K=8, L=3, epochs=500):
    """Published TENDE (one fit per cell, never masks) on the sparse sources: the control that cannot confuse
    a masked lag with a zero because it never masks."""
    return [_tende("sparse", name, n, s, K, L, epochs, [1]) for s in seeds for name in ("sparse_p0.5", "sparse_p0.8")]


def phase_drift_neural(seeds=(0, 1, 2), K=8, L=3):
    """MINE / CCMI / NJEE per window on `drift_lin` at N = 8k / 16k / 32k (comment 7's main dataset, Emma 2026-11-10),
    window counts chosen so the window LENGTHS are the paper's 1000 / 500 / 250 / 125 at every N.  Seed-major order so
    seed 0 completes first.  ~4.3 GPU-h per 8k realisation, scaling with the number of windows (~30 GPU-h per seed)."""
    return [_baseline("tv", "drift_lin", n, s, K, L, m, [n // w for w in (1000, 500, 250, 125)])
            for s in seeds for n in (8000, 16000, 32000) for m in NEURAL]


def phase_drift_lin8k(seeds=(0, 1, 2), K=8, L=3):
    """`drift_lin` at N = 8000 (the paper's drift statistics, new random stream): ATEMPO arms + cheap baselines, so the
    comment-7 rate sweep is 8k / 16k / 32k under one generator."""
    jobs = []
    for s in seeds:
        jobs += [_atempo("tv", "drift_lin", PAPER_TV_N, s, K, L, 400, arm) for arm in ARMS]
        jobs += [_baseline("tv", "drift_lin", PAPER_TV_N, s, K, L, m, NW_DENSE) for m in CHEAP]
    return jobs


def phase_drift_cheap_fill(seeds=(0, 1, 2), K=8, L=3):
    """Cheap baselines on `drift_lin` 16k / 32k at the window counts that give the paper's window LENGTHS (the first
    inventory used fixed counts, so 16k lacks 125-sample windows and 32k lacks 250 and 125).  Existing nw files are kept."""
    return [_baseline("tv", "drift_lin", n, s, K, L, m, [n // w for w in (1000, 500, 250, 125)])
            for s in seeds for n in (16000, 32000) for m in CHEAP]


def phase_tende_loader_windows(seeds=(0, 1, 2), K=8, L=3):
    """'TENDE + depth-sampling loader' refit PER WINDOW on the three Table-3 systems at the paper's window counts, so the
    ladder's per-window half has the loader arm beside published TENDE and ATEMPO lag only."""
    return [_baseline("tv", name, PAPER_TV_N, s, K, L, "tende_loader_perwindow", NW_PAPER[1:])
            for s in seeds for name in ("switch", "switch_sq", "switch_sq_wk")]


def phase_time_append(seeds=(0, 1, 2), K=8, L=3, epochs=400):
    """'TENDE + time input' (Emma, 2026-11-10): series time appended to the network INPUT as one raw column, the naive
    alternative to ATEMPO's embedding path.  One-fit arms on the three Table-3 systems: ATEMPO's encoding + loader with
    time appended (isolates the pathway), the three-slot encoding + loader with time appended ('TENDE + dataloader +
    time input'); and published TENDE per cell with time appended, fit once, seed 0 (~65 min per record)."""
    jobs = [_atempo("tv", name, PAPER_TV_N, s, K, L, epochs, arm)
            for s in seeds for name in ("switch", "switch_sq", "switch_sq_wk") for arm in ("time_append", "tende_loader_time_append")]
    jobs += [_tende("tv", name, PAPER_TV_N, 0, K, L, epochs, [1], time_append=True) for name in ("switch", "switch_sq", "switch_sq_wk")]
    return jobs


def phase_ladder_L2(seeds=(0, 1, 2), K=8, L=2, epochs=400):
    """The TENDE -> ATEMPO ladder at the PAPER's Table-3 setting (K = 8, L = 2; window_breakdown.py's default), so the new
    rows are comparable with the published per-window baselines.  Phase folder tv_L2 (same realisations as tv).  Cheap
    one-fit arms first, then per-window refits, then published TENDE (fit once x 3 seeds, per window and + time seed 0)."""
    SYS3 = ("switch", "switch_sq", "switch_sq_wk")
    jobs = [_atempo("tv_L2", name, PAPER_TV_N, s, K, L, epochs, arm)
            for s in seeds for name in SYS3 for arm in ("lagonly", "time", "tende_loader", "time_append", "tende_loader_time_append")]
    jobs += [_baseline("tv_L2", name, PAPER_TV_N, s, K, L, m, NW_PAPER[1:])
             for s in seeds for name in SYS3 for m in ("atempo_perwindow", "tende_loader_perwindow")]
    # published TENDE at L = 2 (fit once, per window) dropped at Emma's request 2026-11-10: the paper's own
    # per-cell rows stand in; only the + time-input ablation is kept
    jobs += [_tende("tv_L2", name, PAPER_TV_N, 0, K, L, epochs, [1], time_append=True) for name in SYS3]
    return jobs


PHASES = {
    "tv_neural_fill": phase_tv_neural_fill, "ladder_L2": phase_ladder_L2, "time_append": phase_time_append, "tende_loader_windows": phase_tende_loader_windows, "drift_cheap_fill": phase_drift_cheap_fill, "drift_lin8k": phase_drift_lin8k, "drift_neural": phase_drift_neural, "sparse": phase_sparse, "sparse_pub": phase_sparse_pub,
    "tende_loader": phase_tende_loader,
    "tende_pub_tv": phase_tende_pub_tv, "tende_pub_reg": phase_tende_pub_reg, "stationary_atempo": phase_stationary_atempo,
    "tende_pub_windows": phase_tende_pub_windows, "tende_pub_e1": phase_tende_pub_e1,
    "future": phase_future,
    "tv": phase_tv, "tv_baselines": phase_tv_baselines, "tv_baselines_neural": phase_tv_baselines_neural,
    "online": phase_online, "e1": phase_e1, "e1_baselines": phase_e1_baselines,
    "nsweep": phase_nsweep, "nsweep_baselines": phase_nsweep_baselines,
}


def jobs_for(phases):
    out = []
    for p in phases:
        out += PHASES[p]()
    return out


def is_done(job):
    out = Path(job["out"])
    if job["kind"] == "baseline":        # the runner is resumable per window count: done only if every nw file exists
        return out.joinpath("done.json").exists() and all(out.joinpath(f"nw{nw:03d}.npz").exists() for nw in job["n_windows"])
    return (out / "done.json").exists()
