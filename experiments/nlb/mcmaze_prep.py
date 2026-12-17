"""MC_Maze (Neural Latents Benchmark, DANDI 000128): NWB -> one npz for the lag experiments.

Runs in a scratch venv that has pynwb (the project venv does not, and must stay as it is):

    <scratch>/nwbenv/bin/python experiments/nlb/mcmaze_prep.py

Writes data/mc_maze/mc_maze_20ms.npz with, per 20 ms bin over the whole session:
    valid      bin lies inside a recorded trial interval (obs_intervals); gaps between trials are False
    counts     (T, 182) spike counts
    pcs        (T, 20)  PCA of sqrt(counts) lightly smoothed (Gaussian, sigma = one bin), fitted on valid bins
    vel        (T, 2)   hand velocity (mm/s), mean of the 1 kHz samples in the bin
    t_rel      (T,)     time since movement onset of the enclosing trial, s (NaN outside trials)
    trial      (T,)     trial id (-1 outside trials)
    phase      (T,)     0 pre-target, 1 delay (target on -> go cue), 2 reaction (go cue -> onset),
                        3 move 0-200 ms, 4 move 200-400 ms, 5 move 400-700 ms, 6 after 700 ms, -1 outside
The decoder uses `pcs` (20 dims); the estimator uses its first few columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NWB = ROOT / "data" / "mc_maze" / "mc_maze_train.nwb"
OUT = ROOT / "data" / "mc_maze" / "mc_maze_20ms.npz"
BIN = 0.020
N_PCS = 20

io = NWBHDF5IO(str(NWB), "r")
nwb = io.read()
units = nwb.units.to_dataframe()
trials = nwb.trials.to_dataframe()
hv = nwb.processing["behavior"]["hand_vel"]
ts = np.asarray(hv.timestamps[:])
vel_1k = np.asarray(hv.data[:], dtype=np.float32)
print(f"{len(units)} units, {len(trials)} trials, hand_vel {vel_1k.shape} from {ts[0]:.3f} to {ts[-1]:.3f} s")

t_end = max(float(trials.stop_time.max()), float(ts[-1])) + BIN
edges = np.arange(0.0, t_end + BIN, BIN)
T = len(edges) - 1
centres = edges[:-1] + BIN / 2

# spike counts
counts = np.zeros((T, len(units)), dtype=np.float32)
for j, st in enumerate(units.spike_times):
    counts[:, j] = np.histogram(np.asarray(st), bins=edges)[0]

# validity from the recorded intervals (identical for every unit; take the first)
valid = np.zeros(T, dtype=bool)
for lo, hi in np.asarray(units.obs_intervals.iloc[0]):
    valid[(centres >= lo) & (centres <= hi)] = True

# velocity: mean of the 1 kHz samples per bin
idx = np.clip(np.searchsorted(edges, ts, side="right") - 1, 0, T - 1)
vel = np.zeros((T, 2), dtype=np.float32)
n_in = np.bincount(idx, minlength=T)
for d in range(2):
    vel[:, d] = np.bincount(idx, weights=vel_1k[:, d], minlength=T) / np.maximum(n_in, 1)
valid &= n_in > 0

# trial membership, phase, time since movement onset
t_rel = np.full(T, np.nan, dtype=np.float32)
trial_id = np.full(T, -1, dtype=np.int32)
phase = np.full(T, -1, dtype=np.int8)
for tid, tr in trials.iterrows():
    sel = (centres >= tr.start_time) & (centres <= tr.stop_time)
    if not sel.any():
        continue
    trial_id[sel] = tid
    rel = centres[sel] - tr.move_onset_time
    t_rel[sel] = rel
    c = centres[sel]
    ph = np.where(c < tr.target_on_time, 0,
         np.where(c < tr.go_cue_time, 1,
         np.where(c < tr.move_onset_time, 2,
         np.where(rel < 0.2, 3, np.where(rel < 0.4, 4, np.where(rel < 0.7, 5, 6))))))
    phase[sel] = ph

# rates -> PCA (sqrt stabilises Poisson variance; one-bin Gaussian smoothing only)
from scipy.ndimage import gaussian_filter1d

rates = np.sqrt(counts)
rates = gaussian_filter1d(rates, sigma=1.0, axis=0, mode="nearest")
mu = rates[valid].mean(0)
U, S, Vt = np.linalg.svd(rates[valid] - mu, full_matrices=False)
pcs = ((rates - mu) @ Vt[:N_PCS].T).astype(np.float32)
explained = (S[:N_PCS] ** 2 / (S ** 2).sum())
print(f"T={T} bins of {BIN*1e3:.0f} ms, valid {valid.mean():.1%}; PCA explained: first 4 {explained[:4].sum():.2f}, first 20 {explained.sum():.2f}")
print("phase counts (valid bins):", {p: int(((phase == p) & valid).sum()) for p in range(7)})
print(f"speed during move 200-400 ms: {np.hypot(vel[(phase==4)&valid,0], vel[(phase==4)&valid,1]).mean():.0f} mm/s; "
      f"during delay: {np.hypot(vel[(phase==1)&valid,0], vel[(phase==1)&valid,1]).mean():.0f} mm/s")

np.savez_compressed(OUT, centres=centres.astype(np.float32), valid=valid, counts=counts.astype(np.int16), pcs=pcs,
                    vel=vel, t_rel=t_rel, trial=trial_id, phase=phase, explained=explained, bin_s=BIN,
                    heldout=units.heldout.values, trial_move_onset=trials.move_onset_time.values,
                    trial_split=trials.split.values.astype(str))
print("wrote", OUT, f"{OUT.stat().st_size/1e6:.0f} MB")
io.close()
