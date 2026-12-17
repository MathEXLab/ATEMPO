"""NLB MC_RTT (DANDI 000129, monkey Indy 2017-02-02): NWB -> npz in the same 20 ms format as rtt_prep.py.

    <scratch>/nwbenv/bin/python experiments/nlb/nlb_prep.py

Per 20 ms bin: finger position/velocity (x, y), target position, target relative to the finger, a target-jump
indicator, spike counts for the 130 units, 20 PCs of sqrt(counts) smoothed by one bin, and the official NLB split
label of the 600 ms chunk the bin falls in ('train' / 'val'; the hidden test chunks are not in this file).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NWB = ROOT / "data" / "mc_rtt" / "mc_rtt_train.nwb"
OUT = ROOT / "data" / "mc_rtt" / "mc_rtt_50hz.npz"
BIN = 0.020
N_PCS = 20

io = NWBHDF5IO(str(NWB), "r")
nwb = io.read()
beh = nwb.processing["behavior"]
fp = beh["finger_pos"]; fv = beh["finger_vel"]; tp = beh["target_pos"]
rate = fp.rate; t0 = fp.starting_time
n_ms = fp.data.shape[0]
pos_ms = np.asarray(fp.data[:, :2], float); vel_ms = np.asarray(fv.data[:], float); tgt_ms = np.asarray(tp.data[:], float)
# the NWB stores continuous segments; bins are on the 1 kHz grid from t0
step = int(round(BIN * rate)); nb = n_ms // step
clip = lambda a: a[:nb * step].reshape(nb, step, -1)
pos = np.nanmean(clip(pos_ms), 1); vel = np.nanmean(clip(vel_ms), 1); tgt = np.nanmean(clip(tgt_ms), 1)
tb = t0 + np.arange(nb) * BIN
valid = ~(np.isnan(pos).any(1) | np.isnan(vel).any(1) | np.isnan(tgt).any(1))
edges = np.r_[tb, tb[-1] + BIN]
units = nwb.units.to_dataframe()
counts = np.stack([np.histogram(np.asarray(st), bins=edges)[0] for st in units.spike_times], 1).astype(np.int16)
tr = nwb.trials.to_dataframe()
split = np.full(nb, "none", dtype="<U5")
idx = np.searchsorted(tr.start_time.values, tb, side="right") - 1
inside = (idx >= 0) & (tb < tr.stop_time.values[np.clip(idx, 0, len(tr) - 1)])
split[inside] = tr.split.values[idx[inside]]
io.close()

rates = gaussian_filter1d(np.sqrt(counts.astype(float)), sigma=1.0, axis=0, mode="nearest")
ok = valid & (split != "none")
mu = rates[ok].mean(0); U, S, Vt = np.linalg.svd(rates[ok] - mu, full_matrices=False)
pcs = ((rates - mu) @ Vt[:N_PCS].T).astype(np.float32)
jump = np.r_[0, (np.abs(np.diff(tgt, axis=0)).sum(1) > 1e-6)].astype(np.int8)
print(f"{nb} bins ({nb * BIN / 60:.1f} min), valid {valid.mean():.1%}, split counts {dict(zip(*np.unique(split, return_counts=True)))}, "
      f"{int(jump[valid].sum())} target jumps, {counts.shape[1]} units, PCA first 3 / 20: {(S[:3]**2).sum()/(S**2).sum():.2f} / {(S[:N_PCS]**2).sum()/(S**2).sum():.2f}")
print("mean speed (mm/s):", np.hypot(vel[valid, 0], vel[valid, 1]).mean().round(0))
name = "nlb_indy_20170202"
np.savez_compressed(OUT, sessions=np.array([name]), **{f"{name}__{k}": v for k, v in dict(
    t=tb.astype(np.float32), pos=pos.astype(np.float32), vel=vel.astype(np.float32), tgt=tgt.astype(np.float32),
    rel=(tgt - pos).astype(np.float32), jump=jump, spikes=counts, pcs=pcs, valid=valid, split=split).items()})
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
