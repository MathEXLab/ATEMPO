"""Comment 2 as asked: chronological 70/30 split, fit on the past, recover the lag in the FUTURE.

Models from the `future` phase (fitted on the first 8400 of 12000 samples). Future rows are standardised with
the training statistics. Per 300-row window, on the training part (own time) and on the future part:
  persistence   time model read at tau = 1 (the latest fitted regime continues)
  recurrence    time model read at tau* = argmin denoising loss over the tau grid (the window is matched to
                the past regime that explains it best)
  phase         (alternating system only) model fitted on a PHASE axis, read at the window's phase: in range
  lagonly       the model without a time axis
  npeet_train / pcmi_train / ccmi_train   baseline fitted once on the training samples, its lag applied to
                every future window (the only option a method without a time axis has)
  npeet_window  NPEET refitted on the future window itself (reference: what the future actually contains)
Truth is the planted delay at the window's centre.  -> results/surfaces/future_readout/{windows,summary}.csv

    uv run python -m experiments.surfaces.future [--neural]   # --neural adds CCMI (one fit per cell, slow)
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atempo.baselines import estimate                                      # noqa: E402
from atempo.data import build_te_windows                                   # noqa: E402
from experiments.surfaces import inventory as INV                      # noqa: E402
from experiments.surfaces.continuation import denoise_loss_by_tau, TAUS  # noqa: E402
from experiments.surfaces.harness import load_model, rowwise_integrand   # noqa: E402
from experiments.surfaces.readouts import R, top_lag, weighted_lag      # noqa: E402

OUT = R / "future_readout"; OUT.mkdir(exist_ok=True)
K, L, WIN = 8, 3, 300
N, NTR = INV.FUTURE_N, INV.FUTURE_TRAIN


def baseline_matrix(method, src, tgt, seed):
    kw = dict(seed=seed) if method in ("mine", "ccmi", "njee") else {}
    return np.array([[estimate(method, src, tgt, k=k, l=l, **kw) for l in range(1, L + 1)] for k in range(1, K + 1)])


def main(neural: bool):
    recs = []
    for system in INV.FUTURE_SYSTEMS:
        for seed in (0, 1, 2):
            d = R / "future" / f"{system}__n{N}__s{seed}"
            if not (d / "prefix008400" / "done.json").exists():
                print("missing", d.name); continue
            z = np.load(d / "data.npz"); src, tgt, delay = z["src"].astype(float), z["tgt"].astype(float), z["delay"]
            Y, X, Z = build_te_windows(src, tgt, k=K, l=L)                  # rows of the WHOLE record; row i = sample i+K
            n_tr = NTR - K                                                   # rows the model was fitted on
            m_t = load_model(d / "prefix008400" / "model.pt", Y, X, Z)
            m_l = load_model(d / "lagonly_prefix008400" / "model.pt", Y, X, Z)
            m_p = load_model(d / "phase" / "model.pt", Y, X, Z) if (d / "phase" / "model.pt").exists() else None
            period = int(system[5:]) if system.startswith("alt_p") else None
            # baselines fitted once on the training samples
            bl = {m: top_lag(baseline_matrix(m, src[:NTR], tgt[:NTR], seed)) for m in (["npeet", "pcmi"] + (["ccmi"] if neural else []))}
            for part, lo, hi in (("train", 0, n_tr), ("future", n_tr, len(Y))):
                edges = np.linspace(lo, hi, round((hi - lo) / WIN) + 1).astype(int)
                for w in range(len(edges) - 1):
                    rows = np.arange(edges[w], edges[w + 1]); c = (edges[w] + edges[w + 1]) // 2
                    rec = dict(system=system, seed=seed, part=part, window=w, truth=float(delay[c + K]))
                    own_tau = min(c / (n_tr - 1), 1.0)                       # position on the FITTED axis (1 = its end)
                    read = {"persistence": rowwise_integrand(m_t, rows=rows, at_time=(own_tau if part == "train" else 1.0), mc=20, seed=seed).mean(0)}
                    loss = denoise_loss_by_tau(m_t, rows, TAUS, seed=seed + w); tau_star = float(TAUS[int(np.argmin(loss))])
                    read["recurrence"] = rowwise_integrand(m_t, rows=rows, at_time=tau_star, mc=20, seed=seed).mean(0)
                    read["lagonly"] = rowwise_integrand(m_l, rows=rows, mc=20, seed=seed).mean(0)
                    if m_p is not None:
                        ph = (((rows + K) % period) / period).astype(np.float32)
                        m_p._t_series = torch.zeros(len(Y), device=m_p.device); m_p._t_series[rows] = torch.tensor(ph, device=m_p.device)
                        read["phase"] = rowwise_integrand(m_p, rows=rows, mc=20, seed=seed).mean(0)
                    rec["tau_star"] = tau_star
                    for key, M in read.items():
                        rec[f"top_{key}"] = top_lag(M); rec[f"wlag_{key}"] = weighted_lag(M)
                    for mname, lag in bl.items():
                        rec[f"top_{mname}_train"] = lag
                    s_lo, s_hi = edges[w] + K - K, edges[w + 1] + K          # samples spanned by the window's targets
                    rec["top_npeet_window"] = top_lag(baseline_matrix("npeet", src[s_lo:s_hi], tgt[s_lo:s_hi], seed))
                    recs.append(rec)
            df = pd.DataFrame(recs)
            f = df[(df.system == system) & (df.seed == seed) & (df.part == "future")]
            print(f"{system:15s} s{seed}  future: persistence {np.mean(f.top_persistence == f.truth.round()):.2f}  "
                  f"recurrence {np.mean(f.top_recurrence == f.truth.round()):.2f}  lagonly {np.mean(f.top_lagonly == f.truth.round()):.2f}  "
                  f"npeet_train {np.mean(f.top_npeet_train == f.truth.round()):.2f}  npeet_window {np.mean(f.top_npeet_window == f.truth.round()):.2f}"
                  + (f"  phase {np.mean(f.top_phase == f.truth.round()):.2f}" if 'top_phase' in f and f.top_phase.notna().any() else ""), flush=True)
    df = pd.DataFrame(recs); df.to_csv(OUT / "windows.csv", index=False)
    keys = [c[4:] for c in df.columns if c.startswith("top_")]
    for k in keys:
        df[k] = (df[f"top_{k}"] == df.truth.round()).astype(float).where(df[f"top_{k}"].notna())
    summ = df.groupby(["system", "part"])[keys].mean().round(2)
    summ.to_csv(OUT / "summary.csv"); print(summ.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--neural", action="store_true"); a = ap.parse_args()
    main(a.neural)
