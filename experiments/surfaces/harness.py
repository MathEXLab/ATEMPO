"""Fit everything, save the surface, decide the readout later.

One ATEMPO fit per (system, seed, arm) and, per fit, everything a later readout
could want:

    model.pt       the fitted network (EMA + raw weights, standardisation, task
                   table, series-time axis). `load_model` rebuilds the ATEMPO
                   object, so any (k, l, rows, time) query is forward passes.
    rowwise.npz    S[i, k-1, l-1]  the per-row Monte Carlo integrand with the
                   network told the row's own time (time arm) or nothing
                   (lag-only arm). Any window partition is a mean over rows;
                   TE(k, l) over the whole record is S.mean(0).
    grid.npz       G[w, g, k-1, l-1]  rows of window w (W fine windows, edges
                   saved) x time input tau_g: the rows/time decoupled surface of
                   the mechanism probes, at a resolution no window count needs.
                   G.mean(0) is the dense time sweep; the diagonal is the
                   ordinary local readout. Time arm only.
    done.json      timings and the config that produced the files.

The system's realisation and ground truth go next to the arms (data.npz,
meta.json) so baselines can be run on the identical series later.

Baselines (per-window matrices for every window count in a grid, plus fit-once)
are saved as full (K, L) matrices per window; nothing is reduced to a lag.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atempo.data import build_te_windows                                   # noqa: E402
import atempo.estimator as EST                                             # noqa: E402
from atempo.estimator import ATEMPO, _EMA                                   # noqa: E402
from experiments.surfaces.variants import (TENDEDataloader, TENDEPublished, ATEMPOTimeAppend,  # noqa: E402
                                               TENDEDataloaderTimeAppend, TENDEPublishedTimeAppend, ScoreNetTimeAppend)  # (registers 'tende3')
build_lag_encoding = lambda *a, **k: EST.build_lag_encoding(*a, **k)      # noqa: E731
encoding_dim = lambda *a, **k: EST.encoding_dim(*a, **k)                  # noqa: E731
from atempo.network import ScoreNet                                        # noqa: E402

from . import systems as SYS                                                # noqa: E402

FINE_WINDOWS = 64          # W of the grid: every paper window count (8..64) nests in it
GRID_TIMES = 32            # G of the grid
MC_ROWWISE = 30
MC_GRID = 5


def provenance():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True, cwd=ROOT, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return dict(git=sh("git rev-parse --short HEAD"), torch=torch.__version__, numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))


def _atomic_save(path: Path, saver):
    # per-process temp name (two workers of one system may build data.npz at once; the
    # loser of the rename race just finds the file already there); keep the suffix, np.savez appends .npz
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}{path.suffix}")
    saver(tmp)
    try:
        os.replace(tmp, path)
    except FileNotFoundError:
        if not path.exists():
            raise


# ------------------------------------------------------------------ data
def ensure_data(job, sysdir: Path) -> dict:
    """Build (or load) the realisation and its ground truth for a job."""
    sysdir.mkdir(parents=True, exist_ok=True)
    K, L = job["K"], job["L"]
    f = sysdir / "data.npz"
    if not f.exists():
        d = SYS.build(job["system"], job.get("n"), job["seed"])
        src = np.asarray(d["src"], float)
        if src.ndim == 1:
            src = src[:, None]
        tgt = np.asarray(d["tgt"], float)
        arrays = dict(src=src.astype(np.float32), tgt=tgt.astype(np.float32),
                      delay=np.asarray(d["delay"], np.float64), K=K, L=L)
        if d["gt_fn"] is not None:
            arrays["gt"] = np.array([[d["gt_fn"](k, l) for l in range(1, L + 1)]
                                     for k in range(1, K + 1)], np.float64)
        if d["gt_by_delay"]:
            ds = sorted(d["gt_by_delay"])
            arrays["gt_delays"] = np.array(ds, np.float64)
            arrays["gt_by_delay"] = np.array([[[d["gt_by_delay"][m](k, l) for l in range(1, L + 1)]
                                               for k in range(1, K + 1)] for m in ds], np.float64)
        for name, fn in d["extra_gt"].items():
            arrays[f"gt_{name}"] = np.array([[fn(k, l) for l in range(1, L + 1)]
                                             for k in range(1, K + 1)], np.float64)
        _atomic_save(f, lambda p: np.savez(p, **arrays))
        meta = dict(system=job["system"], n=int(len(tgt)), seed=job["seed"], K=K, L=L, direction="src -> tgt",
                    rows="row i is sample i + max(K, L); t_series default = i / (N_rows - 1)",
                    **d["meta"], provenance=provenance())
        (sysdir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    z = np.load(f)
    return dict(src=z["src"].astype(np.float64), tgt=z["tgt"].astype(np.float64), delay=z["delay"])


# ------------------------------------------------------------------ model save / load
def save_model(m: ATEMPO, path: Path, make_kwargs: dict):
    dim_y, dim_x, dim_z = (t.shape[1] for t in m._data)
    payload = dict(
        net=m.net.state_dict(), ema=m.ema.shadow.state_dict(), make_kwargs=make_kwargs, variant=type(m).__name__,
        hidden=m.net.in_proj.out_features, dims=(dim_y, dim_x, dim_z), K=m._K, L=m._L,
        nx=m._nx, nyz=m._nyz,
        norm={k: (np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()) for k, v in m._norm.items()},
        t_series=None if m._t_series is None else m._t_series.cpu().numpy(),
    )
    _atomic_save(path, lambda p: torch.save(payload, p))


def load_model(path: Path, Y, X, Z, device=None) -> ATEMPO:
    """Rebuild a fitted ATEMPO from model.pt and the (Y, X, Z) it was fitted on
    (or any rows of the same construction: they are standardised with the saved
    statistics)."""
    p = torch.load(path, map_location="cpu", weights_only=False)
    kw = dict(p["make_kwargs"])
    kw["device"] = device or ("cuda" if torch.cuda.is_available() else "cpu")
    variant = p.get("variant", "TENDEPublished" if kw.get("encoding") == "tende3" else "ATEMPO")
    cls = {"TENDEPublished": TENDEPublished, "TENDEDataloader": TENDEDataloader, "ATEMPOTimeAppend": ATEMPOTimeAppend,
           "TENDEDataloaderTimeAppend": TENDEDataloaderTimeAppend, "TENDEPublishedTimeAppend": TENDEPublishedTimeAppend}.get(variant, ATEMPO)
    m = cls(**kw)
    m._norm = {k: (np.array(v[0]), np.array(v[1])) for k, v in p["norm"].items()}
    m._data = (m._apply_standardize("Y", Y), m._apply_standardize("X", X), m._apply_standardize("Z", Z))
    m._K, m._L, m._nx, m._nyz = p["K"], p["L"], p["nx"], p["nyz"]
    kls = [(kk, ll) for kk in range(0, m._K + 1) for ll in range(1, m._L + 1)]
    if m.approach == "joint":
        kls.append((0, 0))
    m._task_encs = torch.tensor([build_lag_encoding(kk, ll, m._K, m._L, m.encoding) for kk, ll in kls],
                                device=m.device)
    m._task_kl = torch.tensor(kls, device=m.device, dtype=torch.long)
    dim_y, dim_x, dim_z = p["dims"]
    net_cls = ScoreNetTimeAppend if variant.endswith("TimeAppend") else ScoreNet
    m.net = net_cls(dim_y, dim_x, dim_z, hidden=p["hidden"], n_blocks=m.n_blocks, time_dim=m.time_dim,
                    enc_dim=encoding_dim(m._K, m._L, m.encoding), series_time=m.series_time,
                    series_scale=m.series_scale).to(m.device)
    m.net.load_state_dict(p["net"])
    m.ema = _EMA(m.net, m.ema_decay)
    m.ema.shadow.load_state_dict(p["ema"])
    m._t_series = None if p["t_series"] is None else torch.tensor(p["t_series"], device=m.device)
    return m


# ------------------------------------------------------------------ the surface
@torch.no_grad()
def rowwise_integrand(m: ATEMPO, rows=None, ks=None, ls=None, at_time=None, mc=MC_ROWWISE,
                      batch=4096, seed=0) -> np.ndarray:
    """S[i, a, b] = z_is * E_t,eps[ 0.5 ||eps_hat(k_a, l_b) - eps_hat(0, l_b)||^2 ]  per row
    (estimator 1, conditional form; its mean over rows is ATEMPO.estimate()).
    at_time=None feeds each row its own series time; a float feeds that time to every row.
    One diffusion draw is shared across all (k, l) within an iteration."""
    assert m.approach == "conditional" and m.estimator == 1
    Yt, Xt, Zt = m._data
    N = len(Yt)
    idx = torch.arange(N, device=m.device) if rows is None else torch.as_tensor(rows, device=m.device)
    ks = list(range(1, m._K + 1)) if ks is None else list(ks)
    ls = list(range(1, m._L + 1)) if ls is None else list(ls)
    net = m.ema.shadow.eval()
    z_is = m.sde.importance_normalizer
    encs = {(kk, ll): torch.tensor(build_lag_encoding(kk, ll, m._K, m._L, m.encoding), device=m.device)
            for ll in ls for kk in [0] + ks}
    masks = {kl: m._masks_from_kl(*kl) for kl in encs}
    S = torch.zeros(len(idx), len(ks), len(ls), device=m.device)
    g = torch.Generator(device=m.device).manual_seed(seed)
    for _ in range(mc):
        for start in range(0, len(idx), batch):
            b_idx = idx[start:start + batch]
            y, x, z = Yt[b_idx], Xt[b_idx], Zt[b_idx]
            b = len(b_idx)
            # importance-sampled diffusion time, reproducible via our own generator
            u = torch.rand(b, device=m.device, generator=g)
            t = _t_importance(m.sde, u)
            eps = torch.randn(y.shape, device=m.device, generator=g)
            y_t = m.sde.diffuse(y, t, eps)
            if m.series_time:
                ts = m._t_series[b_idx] if at_time is None else torch.full((b,), float(at_time), device=m.device)
            else:
                ts = None

            def run(kk, ll):
                xm, zm = masks[(kk, ll)]
                return net(y_t, x * xm, z * zm, t, encs[(kk, ll)].expand(b, -1), ts)
            for jb, ll in enumerate(ls):
                e_z = run(0, ll)
                for ia, kk in enumerate(ks):
                    e_xz = run(kk, ll)
                    S[start:start + b, ia, jb] += 0.5 * ((e_xz - e_z) ** 2).sum(dim=1)
    return (z_is * S / mc).cpu().numpy().astype(np.float32)


def _t_importance(sde, u):
    """Inverse-CDF importance sampling of diffusion time from uniform u, mirroring
    VPSDE.sample_t_importance (which draws its own uniforms)."""
    lo, hi = sde._logit_var(sde.t_min), sde._logit_var(1.0)
    v = torch.sigmoid(lo + (hi - lo) * u)
    return sde.t_from_var(v).clamp(sde.t_min, 1.0)


def fine_edges(n_rows: int, W: int = FINE_WINDOWS) -> np.ndarray:
    return np.linspace(0, n_rows, W + 1).astype(int)


@torch.no_grad()
def decoupled_grid(m: ATEMPO, W=FINE_WINDOWS, G=GRID_TIMES, mc=MC_GRID, seed=1):
    """G[w, g, k-1, l-1]: mean integrand over the rows of fine window w with the
    network told series time tau_g (tau on a uniform grid in [0, 1])."""
    N = len(m._data[0])
    edges = fine_edges(N, W)
    taus = np.linspace(0.0, 1.0, G)
    out = np.zeros((W, G, m._K, m._L), np.float32)
    for gi, tau in enumerate(taus):
        S = rowwise_integrand(m, at_time=float(tau), mc=mc, seed=seed + gi)
        for w in range(W):
            out[w, gi] = S[edges[w]:edges[w + 1]].mean(0)
    return out, edges, taus


# ------------------------------------------------------------------ jobs
def _make_kwargs(job, arm):
    return dict(epochs=job["epochs"], seed=job["seed"], series_time=(arm == "time"),
                series_scale=job.get("series_scale", 100.0), batch_size=job.get("batch_size", 256),
                hidden=job.get("hidden"), approach="conditional", estimator=1)


def run_atempo_job(job: dict, out: Path):
    """arm in {time, lagonly, time_surrogate}; prefix_end restricts to the first samples."""
    sysdir = out.parent
    d = ensure_data(job, sysdir)
    src, tgt = d["src"], d["tgt"]
    if job.get("prefix_end"):
        src, tgt = src[:job["prefix_end"]], tgt[:job["prefix_end"]]
    arm = job["arm"]
    if arm == "time_surrogate":                 # shifted-source null: coupling broken, marginals kept
        src = np.roll(src, len(src) // 2, axis=0)
    K, L = job["K"], job["L"]
    Y, X, Z = build_te_windows(src, tgt, k=K, l=L)
    out.mkdir(parents=True, exist_ok=True)
    kw = _make_kwargs(job, "time" if arm.startswith("time") else "lagonly")
    cls = ATEMPO
    if arm == "tende_loader":                   # published encoding, amortised (depth-sampling) loader, one fit
        kw["encoding"] = "tende3"; cls = TENDEDataloader
    elif arm == "time_append":                  # ATEMPO with series time as a raw INPUT column, no embedding path
        cls = ATEMPOTimeAppend
    elif arm == "tende_loader_time_append":     # 'TENDE + dataloader + time input'
        kw["encoding"] = "tende3"; cls = TENDEDataloaderTimeAppend
    t0 = time.time()
    torch.manual_seed(job["seed"])
    # time axis: position in the record (default) or a PHASE, (sample index mod period) / period, when the job
    # gives `phase_period` -- the recurrence structure is then the conditioning variable and a continuation is in range
    t_series = None
    if job.get("phase_period") and arm.startswith("time"):
        samples = np.arange(len(Y)) + max(K, L)
        t_series = ((samples % job["phase_period"]) / job["phase_period"]).astype(np.float32)
    m = cls(**kw).fit(Y, X, Z, k=K, l=L, t_series=t_series)
    fit_s = time.time() - t0
    save_model(m, out / "model.pt", kw)
    t1 = time.time()
    S = rowwise_integrand(m, mc=job.get("mc_rowwise", MC_ROWWISE), seed=job["seed"])
    np.savez(out / "rowwise.npz", S=S, global_kl=S.mean(0).astype(np.float64),
             t_series=(m._t_series.cpu().numpy() if m._t_series is not None else np.array([])),
             n_rows=len(Y), offset=max(K, L))
    row_s = time.time() - t1
    grid_s = 0.0
    if arm == "time" and job.get("grid", True):
        t2 = time.time()
        Gm, edges, taus = decoupled_grid(m, W=job.get("grid_W", FINE_WINDOWS), G=job.get("grid_G", GRID_TIMES),
                                         mc=job.get("mc_grid", MC_GRID), seed=job["seed"] + 1000)
        np.savez(out / "grid.npz", G=Gm, edges=edges, taus=taus)
        grid_s = time.time() - t2
    (out / "done.json").write_text(json.dumps(dict(
        job=job, fit_seconds=fit_s, rowwise_seconds=row_s, grid_seconds=grid_s, n_rows=len(Y),
        hidden=m.net.in_proj.out_features, global_kl=S.mean(0).tolist(), provenance=provenance()),
        indent=2, default=str))


def run_baseline_job(job: dict, out: Path):
    """Full (K, L) matrix per window for `method` at every window count in job['n_windows']
    (1 = fit once on the whole record). Resumable per window count."""
    from atempo.baselines import estimate
    from atempo.estimator import transfer_entropy_profile
    sysdir = out.parent
    d = ensure_data(job, sysdir)
    src, tgt = d["src"], d["tgt"]
    K, L, method, seed = job["K"], job["L"], job["method"], job["seed"]
    out.mkdir(parents=True, exist_ok=True)
    T = len(tgt)
    for nw in job["n_windows"]:
        f = out / f"nw{nw:03d}.npz"
        if f.exists():
            continue
        edges = np.linspace(0, T, nw + 1).astype(int)
        M = np.full((nw, K, L), np.nan)
        secs = np.zeros(nw)
        for w in range(nw):
            lo, hi = int(edges[w]), int(edges[w + 1])
            if hi - lo <= K + L + 5:
                continue
            t0 = time.time()
            s, g = src[lo:hi], tgt[lo:hi]
            if method == "atempo_perwindow":
                M[w] = transfer_entropy_profile(s, g, max_k=K, max_l=L, epochs=job.get("epochs_perwindow", 400),
                                                seed=seed)
            elif method == "tende_loader_perwindow":
                # 'TENDE + depth-sampling loader' refit on this window's samples only (the reviewer's "fitted per
                # window" case): three-slot encoding, amortised loader, one network per window, all cells read from it
                Yw, Xw, Zw = build_te_windows(s, g, k=K, l=L)
                torch.manual_seed(seed)
                mw = TENDEDataloader(epochs=job.get("epochs_perwindow", 400), seed=seed, series_time=False,
                                     approach="conditional", estimator=1, encoding="tende3").fit(Yw, Xw, Zw, k=K, l=L)
                M[w] = [[mw.estimate(mc_iters=10, k=k, l=l) for l in range(1, L + 1)] for k in range(1, K + 1)]
            else:
                kw = dict(seed=seed) if method in ("mine", "ccmi", "njee") else {}
                M[w] = [[estimate(method, s, g, k=k, l=l, **kw) for l in range(1, L + 1)]
                        for k in range(1, K + 1)]
            secs[w] = time.time() - t0
        _atomic_save(f, lambda p: np.savez(p, M=M, edges=edges, seconds=secs))
    (out / "done.json").write_text(json.dumps(dict(job=job, provenance=provenance()), indent=2, default=str))


def run_tende_cells_job(job: dict, out: Path):
    """Published TENDE: one fit per (k, l) cell for every window count in job['n_windows'] (1 = whole record).
    Saves, per window count, M[w, k-1, l-1] (the cell's estimate on its window) and S[t, k-1, l-1], the per-row
    integrand of the cell's own model aligned to TARGET SAMPLE index t (NaN where a cell has no row), so any
    later window partition of the fit-once arm, or any readout of the per-window arm, is a mean over rows.
    Models of the fit-once arm are kept (cells/model_k{k}_l{l}.pt). Resumable per window count."""
    sysdir = out.parent
    d = ensure_data(job, sysdir)
    src, tgt = d["src"], d["tgt"]
    K, L, seed, T = job["K"], job["L"], job["seed"], len(tgt)
    out.mkdir(parents=True, exist_ok=True)
    for nw in job["n_windows"]:
        f = out / f"nw{nw:03d}.npz"
        if f.exists():
            continue
        edges = np.linspace(0, T, nw + 1).astype(int)
        M = np.full((nw, K, L), np.nan)
        S = np.full((T, K, L), np.nan, np.float32)
        secs = np.zeros((nw, K, L))
        for w in range(nw):
            lo, hi = int(edges[w]), int(edges[w + 1])
            if hi - lo <= K + L + 5:
                continue
            for k in range(1, K + 1):
                for l in range(1, L + 1):
                    t0 = time.time()
                    Y, X, Z = build_te_windows(src[lo:hi], tgt[lo:hi], k=k, l=l)
                    kw = dict(epochs=job["epochs"], seed=seed, series_time=False, hidden=job.get("hidden"),
                              batch_size=job.get("batch_size", 256), approach="conditional", estimator=1, encoding="tende3")
                    torch.manual_seed(seed)
                    if job.get("time_append"):          # ablation: published TENDE with the record position appended
                        kw["series_time"] = True        # to its input (position in the WHOLE record, in [0, 1])
                        ts = (np.arange(len(Y)) + lo + max(k, l)) / max(T - 1, 1)
                        m = TENDEPublishedTimeAppend(**kw).fit(Y, X, Z, k=k, l=l, t_series=ts.astype(np.float32))
                    else:
                        m = TENDEPublished(**kw).fit(Y, X, Z, k=k, l=l)
                    Sc = rowwise_integrand(m, ks=[k], ls=[l], mc=job.get("mc_rowwise", MC_ROWWISE), seed=seed)[:, 0, 0]
                    M[w, k - 1, l - 1] = Sc.mean()
                    S[lo + max(k, l):hi, k - 1, l - 1] = Sc          # row i of this cell is sample lo + max(k, l) + i
                    secs[w, k - 1, l - 1] = time.time() - t0
                    if nw == 1 and job.get("save_models", True):
                        (out / "cells").mkdir(exist_ok=True)
                        save_model(m, out / "cells" / f"model_k{k}_l{l}.pt", kw)
            print(f"  nw={nw} window {w + 1}/{nw}: {secs[w].sum() / 60:.1f} min for {K * L} cells", flush=True)
        _atomic_save(f, lambda p: np.savez(p, M=M, S=S, edges=edges, seconds=secs))
    (out / "done.json").write_text(json.dumps(dict(job=job, provenance=provenance()), indent=2, default=str))


def run_job(job: dict):
    out = Path(job["out"])
    if job["kind"] == "atempo":
        run_atempo_job(job, out)
    elif job["kind"] == "baseline":
        run_baseline_job(job, out)
    elif job["kind"] == "tende_cells":
        run_tende_cells_job(job, out)
    else:
        raise ValueError(job["kind"])
