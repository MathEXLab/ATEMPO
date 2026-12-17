"""Comment 2: lag recovery on a HELD-OUT CONTINUATION whose change timing or pattern differs from the
fitted recording, with no refit. Uses the saved time-arm models of the `tv` phase.

For each fitted model (switch / switch_sq, N=8000, change at 0.5) and each continuation B (an independent
realisation with the change at 0.25, 0.5 or 0.75, a linear drift 2->5, or a constant lag), rows of B are
standardised with the training statistics and read per 250-row window in three ways:
  naive      network told the window's own position in B (replays the training schedule)
  matched    network told tau* = argmin over a tau grid of the denoising loss on the window's rows
             (regime identification by likelihood; common random numbers across tau), lag read at tau*
  lagonly    the lag-only model (no time axis), for reference
The planted lag at the window centre is the truth.   -> results/surfaces/continuation/*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atempo.data import build_te_windows                                   # noqa: E402
from atempo.estimator import build_lag_encoding                            # noqa: E402
from experiments.surfaces import systems as SYS                        # noqa: E402
from experiments.surfaces.harness import load_model, rowwise_integrand, _t_importance  # noqa: E402
from experiments.surfaces.readouts import R, top_lag, weighted_lag, truth_at_centres   # noqa: E402

OUT = R / "continuation"; OUT.mkdir(exist_ok=True)
K, L, N, WIN = 8, 3, 8000, 250
TAUS = np.linspace(0, 1, 33)


@torch.no_grad()
def denoise_loss_by_tau(m, rows, taus, mc=16, seed=0):
    """E ||eps - eps_hat(y_t, x, z, t, enc(K, L), tau)||^2 over the rows, one value per tau,
    with the same (t, eps) draws for every tau."""
    Yt, Xt, Zt = (a[rows] for a in m._data)
    net = m.ema.shadow.eval()
    enc = torch.tensor(build_lag_encoding(m._K, m._L, m._K, m._L, m.encoding), device=m.device).expand(len(rows), -1)
    g = torch.Generator(device=m.device).manual_seed(seed)
    out = np.zeros(len(taus))
    for _ in range(mc):
        t = _t_importance(m.sde, torch.rand(len(rows), device=m.device, generator=g))
        eps = torch.randn(Yt.shape, device=m.device, generator=g)
        y_t = m.sde.diffuse(Yt, t, eps)
        for i, tau in enumerate(taus):
            ts = torch.full((len(rows),), float(tau), device=m.device)
            out[i] += ((eps - net(y_t, Xt, Zt, t, enc, ts)) ** 2).sum(1).mean().item()
    return out / mc


def continuations(family, seed):
    if family == "switch":
        names = [("switch_f0.25", "change at 0.25"), ("switch_f0.5", "change at 0.5 (same schedule)"),
                 ("switch_f0.75", "change at 0.75"), ("drift_lin", "drift 2->5 (pattern unseen)"),
                 ("null_lin", "constant lag 3 (unseen)")]
    else:
        names = [("switchsq_f0.25", "change at 0.25"), ("switchsq_f0.5", "change at 0.5 (same schedule)"),
                 ("switchsq_f0.75", "change at 0.75")]
    for name, label in names:
        d = SYS.build(name, N, 1000 + seed)          # a realisation the model never saw
        yield name, label, np.atleast_2d(d["src"].T).T, d["tgt"], d["delay"]


def main():
    rows_out = []
    for family in ["switch", "switch_sq"]:
        for seed in [0, 1, 2]:
            d = R / "tv" / f"{family}__n{N}__s{seed}"
            z = np.load(d / "data.npz")
            Ytr, Xtr, Ztr = build_te_windows(z["src"].astype(float), z["tgt"].astype(float), k=K, l=L)
            m_time = load_model(d / "time" / "model.pt", Ytr, Xtr, Ztr)
            m_lag = load_model(d / "lagonly" / "model.pt", Ytr, Xtr, Ztr)
            for cname, label, src, tgt, delay in continuations(family, seed):
                Y, X, Z = build_te_windows(src, tgt, k=K, l=L)
                for m in (m_time, m_lag):                       # held-out rows, training standardisation
                    m._data = (m._apply_standardize("Y", Y), m._apply_standardize("X", X), m._apply_standardize("Z", Z))
                n = len(Y)
                m_time._t_series = torch.linspace(0, 1, n, device=m_time.device)
                edges = np.linspace(0, n, n // WIN + 1).astype(int)
                truth = truth_at_centres(delay[K:], len(edges) - 1)
                S_naive = rowwise_integrand(m_time, mc=20, seed=seed)                 # own position in B
                S_lag = rowwise_integrand(m_lag, mc=20, seed=seed)
                for w in range(len(edges) - 1):
                    rows = np.arange(edges[w], edges[w + 1])
                    loss = denoise_loss_by_tau(m_time, rows, TAUS, seed=seed + w)
                    tau_star = float(TAUS[int(np.argmin(loss))])
                    S_match = rowwise_integrand(m_time, rows=rows, at_time=tau_star, mc=20, seed=seed)
                    rec = dict(family=family, seed=seed, continuation=cname, label=label, window=w,
                               centre=(edges[w] + edges[w + 1]) / 2 / n, truth=float(truth[w]), tau_star=tau_star,
                               loss_gap=float(loss.max() - loss.min()))
                    for key, M in [("naive", S_naive[rows].mean(0)), ("matched", S_match.mean(0)),
                                   ("lagonly", S_lag[rows].mean(0))]:
                        rec[f"top_{key}"] = top_lag(M); rec[f"wlag_{key}"] = weighted_lag(M)
                    rows_out.append(rec)
                print(f"{family} s{seed} {cname:15s} naive {np.mean([r['top_naive']==round(r['truth']) for r in rows_out if r['continuation']==cname and r['seed']==seed and r['family']==family]):.2f} "
                      f"matched {np.mean([r['top_matched']==round(r['truth']) for r in rows_out if r['continuation']==cname and r['seed']==seed and r['family']==family]):.2f}", flush=True)
    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "windows.csv", index=False)
    summ = df.assign(naive=(df.top_naive == df.truth.round()), matched=(df.top_matched == df.truth.round()),
                     lagonly=(df.top_lagonly == df.truth.round())) \
             .groupby(["family", "label"])[["naive", "matched", "lagonly"]].mean().round(2)
    summ.to_csv(OUT / "summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
