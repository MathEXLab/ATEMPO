"""Random-target reaching (O'Doherty, Cardoso, Makin, Sabes 2017; Zenodo 583331): .mat sessions -> one npz.

Runs in the scratch venv that has h5py (the project venv must stay as it is):

    <scratch>/nwbenv/bin/python experiments/nlb/rtt_prep.py

For every indy_*.mat / loco_*.mat under data/rtt/, resample the 250 Hz behaviour to 50 Hz
(20 ms bins) and store, per session: hand position and velocity (mm, mm/s), target position, target relative
to the hand, a target-jump indicator, and spike counts per unit (sorted units of all channels, hash excluded).
"""

from __future__ import annotations

import glob
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "rtt"
STEP = 5                              # 250 Hz -> 50 Hz
OUT = DATA / "rtt_50hz.npz"

sessions = {}
for f in sorted(glob.glob(str(DATA / "*.mat"))):
    name = Path(f).stem
    with h5py.File(f, "r") as h:
        t = h["t"][()].ravel()
        cp = h["cursor_pos"][()]; tp = h["target_pos"][()]
        cp = cp if cp.shape[0] == 2 else cp.T; tp = tp if tp.shape[0] == 2 else tp.T
        n = len(t) // STEP * STEP
        pos = cp[:, :n].reshape(2, -1, STEP).mean(2).T                       # (T, 2)
        tgt = tp[:, :n].reshape(2, -1, STEP).mean(2).T
        tb = t[:n:STEP]                                                       # bin start times
        edges = np.r_[tb, tb[-1] + STEP / 250]
        # spikes: h["spikes"] is (n_units, n_channels) of references; unit 0 is the hash
        sp = h["spikes"]; n_units, n_ch = sp.shape
        counts = []
        for c in range(n_ch):
            for u in range(1, n_units):
                ref = sp[u, c]
                st = h[ref][()].ravel() if ref else np.array([])
                if len(st) < 100:
                    continue
                counts.append(np.histogram(st, bins=edges)[0])
        counts = np.stack(counts, 1).astype(np.int16) if counts else np.zeros((len(tb), 0), np.int16)
    vel = np.gradient(pos, axis=0) * (250 / STEP)
    jump = np.r_[0, (np.abs(np.diff(tgt, axis=0)).sum(1) > 0)].astype(np.int8)
    sessions[name] = dict(t=tb.astype(np.float32), pos=pos.astype(np.float32), vel=vel.astype(np.float32), tgt=tgt.astype(np.float32),
                          rel=(tgt - pos).astype(np.float32), jump=jump, spikes=counts)
    print(f"{name}: {len(tb)} bins ({len(tb) / 50 / 60:.1f} min), {int(jump.sum())} target jumps, {counts.shape[1]} units, "
          f"mean speed {np.hypot(vel[:, 0], vel[:, 1]).mean():.0f} mm/s")

np.savez_compressed(OUT, sessions=np.array(list(sessions)), **{f"{k}__{v}": arr for k, d in sessions.items() for v, arr in d.items()})
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
