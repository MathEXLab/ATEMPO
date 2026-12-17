"""Readouts over the saved surfaces. Nothing here fits anything.

Conventions (the paper's): the detected lag of a (K, L) matrix is the argmax over
k of the marginal gain averaged over l; a window's truth is the planted delay at
its centre sample.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from atempo.metrics import detect_lags, marginal_gains  # noqa: E402

R = ROOT / "results" / "surfaces"
ARMS = {"time": "ATEMPO", "lagonly": "ATEMPO (lag only)"}
BL_NAMES = {"npeet": "NPEET", "mine": "MINE", "ccmi": "CCMI", "njee": "NJEE", "liang": "Liang-Kleeman",
            "pcmi": "PCMI", "dtw": "DTW", "atempo_perwindow": "ATEMPO lag only (per-window)",
            "tende_loader_perwindow": "TENDE + depth-sampling loader (per-window)"}
TE_METHODS = ["npeet", "mine", "ccmi", "njee", "pcmi"]       # estimate TE in nats (liang, dtw do not)


# ------------------------------------------------------------------ loading
def sysdirs(phase, system, n=None):
    pat = f"{system.replace(':', '-')}__n{n if n else '*'}__s*"
    return sorted(R.glob(f"{phase}/{pat}"), key=lambda d: int(d.name.split("__s")[1]))


def load(d: Path) -> dict:
    z = np.load(d / "data.npz")
    meta = json.loads((d / "meta.json").read_text())
    K, L = int(z["K"]), int(z["L"])
    out = dict(dir=d, K=K, L=L, meta=meta, delay=z["delay"], delay_rows=z["delay"][max(K, L):],
               gt=z["gt"] if "gt" in z else None,
               gt_delays=z["gt_delays"] if "gt_delays" in z else None,
               gt_by_delay=z["gt_by_delay"] if "gt_by_delay" in z else None)
    for arm in ("time", "lagonly", "time_surrogate"):
        f = d / arm / "rowwise.npz"
        if f.exists():
            out[arm] = np.load(f)["S"]
    g = d / "time" / "grid.npz"
    if g.exists():
        gz = np.load(g)
        out["grid"], out["grid_edges"], out["grid_taus"] = gz["G"], gz["edges"], gz["taus"]
    return out


def baseline_mats(d: Path, method: str, nw: int):
    f = d / f"bl_{method}" / f"nw{nw:03d}.npz"
    return np.load(f)["M"] if f.exists() else None


def gt_matrix_for_delay(s: dict, m: float):
    i = int(np.argmin(np.abs(s["gt_delays"] - m)))
    return s["gt_by_delay"][i]


# ------------------------------------------------------------------ elementary readouts
def gains(M):
    """marginal gain per source lag, averaged over l (the paper's detection statistic)."""
    return marginal_gains(np.asarray(M)).mean(axis=1)


def top_lag(M):
    return int(np.argmax(gains(M))) + 1


def weighted_lag(M):
    g = np.clip(gains(M), 0, None)
    k = np.arange(1, len(g) + 1)
    return float((k * g).sum() / g.sum()) if g.sum() > 0 else np.nan


def saturation_lag(M, frac=0.95, l=0, floor=None):
    """smallest k with TE(k, l) >= frac * TE(K, l), after subtracting `floor` (a null level)."""
    te = np.asarray(M)[:, l] - (0.0 if floor is None else floor)
    full = te[-1]
    if full <= 0:
        return np.nan
    return int(np.argmax(te >= frac * full)) + 1


def edges_for(n_rows, nw):
    return np.linspace(0, n_rows, nw + 1).astype(int)


def window_mats(S, nw):
    """(nw, K, L) window means of a per-row surface."""
    e = edges_for(len(S), nw)
    return np.stack([S[e[w]:e[w + 1]].mean(0) for w in range(nw)])


def truth_at_centres(delay_rows, nw):
    e = edges_for(len(delay_rows), nw)
    return np.array([delay_rows[(e[w] + e[w + 1]) // 2] for w in range(nw)])


# ------------------------------------------------------------------ tables
def detection_rows(phase, systems, nws, methods_pw, methods_once=(), arms=("time", "lagonly")):
    """Per (system, seed, method, window length): detection rate of the planted lag at window centres.
    ATEMPO arms are read from the per-row surface at every nw; per-window baselines from their
    matrices; `methods_once` use their nw=1 matrix applied to every window."""
    rows = []
    for system in systems:
        for d in sysdirs(phase, system):
            s = load(d)
            seed = int(d.name.split("__s")[1])
            for nw in nws:
                truth = np.round(truth_at_centres(s["delay_rows"], nw)).astype(int)
                win = len(s["delay"]) // nw
                for arm in arms:
                    if arm in s:
                        det = np.array([top_lag(M) for M in window_mats(s[arm], nw)])
                        rows.append(dict(system=system, seed=seed, method=ARMS[arm], fit="once", win_len=win,
                                         rate=float((det == truth).mean()), abs_err=float(np.abs(det - truth).mean())))
                for m in methods_pw:
                    M = baseline_mats(d, m, nw)
                    if M is None:
                        continue
                    ok = ~np.isnan(M[:, 0, 0])
                    det = np.array([top_lag(Mw) if o else -1 for Mw, o in zip(M, ok)])
                    rows.append(dict(system=system, seed=seed, method=BL_NAMES[m], fit="per window", win_len=win,
                                     rate=float((det == truth).mean()), abs_err=float(np.abs(det - truth)[ok].mean())))
                for m in methods_once:
                    M = baseline_mats(d, m, 1)
                    if M is None:
                        continue
                    det = np.full(nw, top_lag(M[0]))
                    rows.append(dict(system=system, seed=seed, method=BL_NAMES[m], fit="once", win_len=win,
                                     rate=float((det == truth).mean()), abs_err=float(np.abs(det - truth).mean())))
    return pd.DataFrame(rows)


def pivot_rate(df, value="rate", by=("fit", "method")):
    t = df.groupby(list(by) + ["win_len"])[value].mean().unstack("win_len")
    return t[sorted(t.columns, reverse=True)].round(2)


def stationary_rows(phase, systems, n=None, methods=TE_METHODS, arms=("time", "lagonly")):
    """Per (system, seed, method): TE at the deepest lag vs ground truth, rel. error at the (last) true
    lag, top-1 detection of the (last) true lag, 95 % saturation lag, and the recovered lag set
    (the paper's detector, gain > max(0.25 x largest gain, 0.01 nats), for every method; also whether the top-m
    gains are the planted set, m = number of planted lags)."""
    rows = []
    for system in systems:
        for d in sysdirs(phase, system, n):
            s = load(d)
            if s["gt"] is None:
                continue
            seed = int(d.name.split("__s")[1])
            gt = s["gt"]
            lags = _true_lags(s)
            k_true = max(lags) if lags else None
            sur_gain = gains(s["time_surrogate"].mean(0)).max() if "time_surrogate" in s else None
            cands = [(ARMS[a], s[a].mean(0)) for a in arms if a in s]
            for m in methods:
                M = baseline_mats(d, m, 1)
                if M is not None:
                    cands.append((BL_NAMES[m], M[0]))
            for name, M in cands:
                g = gains(M)
                # the paper's detector: gain > max(0.25 * largest gain, 0.01 nats), every method alike
                lagset = detect_lags(M)
                topm = sorted(int(k) + 1 for k in np.argsort(g)[::-1][:max(len(lags), 1)])
                above_null = ([int(k) + 1 for k in np.where(g > sur_gain)[0]] if sur_gain is not None else None)
                rows.append(dict(
                    system=system, seed=seed, method=name,
                    te_full=float(M[-1, 0]), gt_full=float(gt[-1, 0]),
                    rel_err_full=float(abs(M[-1, 0] - gt[-1, 0]) / max(abs(gt[-1, 0]), 1e-12)),
                    rel_err_true=(float(abs(M[k_true - 1, 0] - gt[k_true - 1, 0]) / max(abs(gt[k_true - 1, 0]), 1e-12))
                                  if k_true else np.nan),
                    profile_rmse=float(np.sqrt(((M[:, 0] - gt[:, 0]) ** 2).mean())),
                    top1=int(top_lag(M) == (lags[0] if len(lags) == 1 else -1)) if len(lags) == 1 else np.nan,
                    sat_lag=saturation_lag(M), sat_lag_gt=saturation_lag(gt),
                    lagset=tuple(lagset), lagset_ok=int(set(lagset) == set(lags)) if lags else np.nan,
                    topm_ok=int(set(topm) == set(lags)) if lags else np.nan,
                    n_above_null=(len(above_null) if above_null is not None else np.nan),
                    true_lags=tuple(lags)))
    return pd.DataFrame(rows)


def _true_lags(s):
    meta = s["meta"]
    for key in ("true_lags", "coupling_lags", "lags"):
        if key in meta and meta[key]:
            return [int(x) for x in meta[key]]
    if "couplings" in meta:
        return sorted(int(k) for k in meta["couplings"])
    d0 = s["delay"][0]
    return [int(d0)] if np.isfinite(d0) else []


def online_rows(systems=("switch_f0.3", "switch_f0.5", "switch_f0.7", "switchsq_f0.3", "switchsq_f0.5",
                          "switchsq_f0.7"), last_rows=500):
    """Readout at the end of each prefix fit: top lag over the last `last_rows` rows (own time)."""
    rows = []
    for system in systems:
        for d in sysdirs("online", system):
            seed = int(d.name.split("__s")[1])
            frac = float(system.split("_f")[1])
            n = int(d.name.split("__n")[1].split("__")[0])
            cp = int(frac * n)
            for p in sorted(d.glob("prefix*")):
                f = p / "rowwise.npz"
                if not f.exists():
                    continue
                S = np.load(f)["S"]
                end = int(p.name[6:])
                M = S[-last_rows:].mean(0)
                rows.append(dict(system=system, family="linear" if system.startswith("switch_") else "squared",
                                 frac=frac, seed=seed, prefix_end=end, after=end - cp, top=top_lag(M),
                                 weighted=weighted_lag(M)))
    return pd.DataFrame(rows)


def latency(df):
    """Samples after the change until the end-of-record readout says 5 and never reverts."""
    out = []
    for (system, seed), g in df.groupby(["system", "seed"]):
        g = g.sort_values("after")
        post = g[g.after >= 0]
        ok = (post.top.values == 5)
        lat = np.nan
        for i in range(len(ok)):
            if ok[i:].all():
                lat = post.after.values[i]
                break
        pre_ok = (g[g.after < 0].top.values == 2).all()
        out.append(dict(system=system, seed=seed, latency=lat, controls_before_change_ok=pre_ok))
    return pd.DataFrame(out)


def dense_sweep(s, l=0):
    """(taus, K) TE(k, tau) from the decoupled grid, all rows, and the weighted lag per tau."""
    sweep = s["grid"].mean(0)[:, :, l]                       # (G, K)
    wl = np.array([weighted_lag(sweep[g][:, None]) for g in range(len(sweep))])
    tl = np.array([top_lag(sweep[g][:, None]) for g in range(len(sweep))])
    return s["grid_taus"], sweep, wl, tl


def truth_at_tau(s, taus):
    d = s["delay_rows"]
    return np.array([d[min(int(round(t * (len(d) - 1))), len(d) - 1)] for t in taus])


def null_change_rows(systems=("null", "null_lin"), nws=(8, 16, 32, 64), methods_pw=("npeet", "ccmi", "mine", "njee", "pcmi", "liang", "dtw", "atempo_perwindow")):
    """On a constant-lag system: fraction of windows whose detected lag differs from the record-level lag
    (invented variation)."""
    rows = []
    for system in systems:
        for d in sysdirs("tv", system):
            s = load(d)
            seed = int(d.name.split("__s")[1])
            for nw in nws:
                win = len(s["delay"]) // nw
                for arm in ("time", "lagonly"):
                    det = np.array([top_lag(M) for M in window_mats(s[arm], nw)])
                    rows.append(dict(system=system, seed=seed, method=ARMS[arm], win_len=win,
                                     changed=float((det != 3).mean())))
                for m in methods_pw:
                    M = baseline_mats(d, m, nw)
                    if M is None:
                        continue
                    det = np.array([top_lag(Mw) for Mw in M if not np.isnan(Mw[0, 0])])
                    rows.append(dict(system=system, seed=seed, method=BL_NAMES[m], win_len=win,
                                     changed=float((det != 3).mean())))
    return pd.DataFrame(rows)


def inventory_summary():
    rows = []
    for ph in sorted(p.name for p in R.iterdir() if p.is_dir() and p.name != "logs"):
        fits = list(R.glob(f"{ph}/*/*/done.json"))
        secs = []
        for f in fits:
            j = json.loads(f.read_text())
            if "fit_seconds" in j:
                secs.append(j["fit_seconds"])
        rows.append(dict(phase=ph, systems=len(list(R.glob(f"{ph}/*/data.npz"))), jobs=len(fits),
                         atempo_fits=len(secs), median_fit_min=np.median(secs) / 60 if secs else np.nan,
                         fit_hours=sum(secs) / 3600))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ comment 4: W5K leaderboard placement
W5K = Path(__file__).resolve().parents[2] / "WEATHER-5K"
W5K_VARS = ["TMP", "DEW", "WND_RATE", "WND_ANGLE", "SLP"]        # the README's column order
SIGMA_W5K = dict(TMP=13.08167293, DEW=12.13875438, WND_ANGLE=99.67403125, WND_RATE=2.65729403, SLP=9.17480999)
_METRIC_VAR = {"Temperature": "TMP", "Dewpoint Temperature": "DEW", "Wind Angle": "WND_ANGLE",
               "Wind Rate": "WND_RATE", "Sea-level Pressure": "SLP"}


def w5k_leaderboard(pred_len=168):
    """The benchmark README's published table (all 5,672 stations), one row per model at `pred_len`:
    MAE and MSE per variable in raw units, the README's overall MSE, and the benchmark-normalised MSE."""
    import re
    html = (W5K / "README.md").read_text()
    rows = []
    for block in re.findall(r'<td rowspan="4">(.*?)</td>(.*?)(?=<td rowspan="4">|</table>)', html, flags=re.S):
        name = re.sub(r"<.*?>|🥇|🥈|🥉|\d(st|nd|rd)\b", "", block[0]).strip()
        cells = [re.sub(r"<.*?>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)(?=<td[^>]*>|</tr>)", block[1], flags=re.S)]
        # rows of 13 cells: lead time + 12 numbers
        for i in range(0, len(cells) - 12, 13):
            if cells[i] == str(pred_len):
                nums = [float(c) if c else np.nan for c in cells[i + 1:i + 13]]
                rec = dict(model=name, source="W5K leaderboard (README)")
                for j, v in enumerate(W5K_VARS):
                    rec[f"MAE_{v}"], rec[f"MSE_{v}"] = nums[2 * j], nums[2 * j + 1]
                rec["MAE_overall"], rec["MSE_overall"] = nums[10], nums[11]
                rows.append(rec)
    df = pd.DataFrame(rows)
    df["MSE_norm"] = np.mean([df[f"MSE_{v}"] / SIGMA_W5K[v] ** 2 for v in W5K_VARS], axis=0)
    return df


def w5k_ours(models=("iTransformer", "DLinear")):
    """Our all-station runs (benchmark recipe, pred_len 168): mean over the available seeds of the
    per-variable test MSE/MAE from each checkpoint's metric.csv, with the seed count."""
    arms = {"w5k_contig48_pl168": "default (recent 48 h)", "w5kall_atempo48": "ATEMPO 48 lags",
            "w5kall_recent336": "full 336 h window"}
    rows = []
    for model in models:
        for mid, label in arms.items():
            per_seed = []
            for d in sorted(W5K.glob(f"checkpoints/global_forecast_{model}_{mid}_Global_*")) + \
                     sorted(W5K.glob(f"checkpoints/global_forecast_{model}_{mid}_s20*_Global_*")):
                f = d / "metric.csv"
                if not f.exists():
                    continue
                m = pd.read_csv(f).set_index("Variable")
                rec = {}
                for long, v in _METRIC_VAR.items():
                    rec[f"MSE_{v}"], rec[f"MAE_{v}"] = m.loc[long, "MSE"], m.loc[long, "MAE"]
                per_seed.append(rec)
            if not per_seed:
                continue
            ps = pd.DataFrame(per_seed)
            rec = dict(model=f"{model} + {label}", source=f"ours, all stations, {len(ps)} seed(s)")
            for c in ps.columns:
                rec[c] = ps[c].mean()
            rec["MSE_overall"] = np.mean([rec[f"MSE_{v}"] for v in W5K_VARS])
            rec["MAE_overall"] = np.mean([rec[f"MAE_{v}"] for v in W5K_VARS])
            rec["MSE_norm"] = np.mean([rec[f"MSE_{v}"] / SIGMA_W5K[v] ** 2 for v in W5K_VARS])
            rec["MSE_norm_sd"] = ps.apply(lambda r: np.mean([r[f"MSE_{v}"] / SIGMA_W5K[v] ** 2 for v in W5K_VARS]), axis=1).std(ddof=0)
            rec["n_seeds"] = len(ps)
            rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ TENDE vs ATEMPO ablation ladder
BENCH = Path(__file__).resolve().parents[2] / "results" / "synthetic" / "bench"


def _bench_matrix(arm, system, seed):
    """The paper's bench result (results/synthetic/bench): M_xy (K, L) and runtime for `arm` in
    {fixed (per-cell sub-grid), amortized (ATEMPO lag only), timeaxis (ATEMPO)}; None if absent."""
    f = BENCH / f"{arm}__{system}__seed{seed}" / "matrices.json"
    if not f.exists():
        return None
    rec = json.loads(f.read_text())[0]
    return np.array(rec["M_xy"]), rec.get("runtime_s", np.nan) / 60


def ablation_rows(phase, systems, n=None):
    """Per (system, seed, arm): TE at the true lag vs truth, profile RMSE, top-1 and minutes, for the arms of the
    TENDE -> ATEMPO ladder that exist in the surfaces (TENDE (published) from bl_tende3, TENDE + dataloader,
    ATEMPO lag only, ATEMPO) and, for registry systems, the paper's bench arms on the same realisation."""
    rows = []
    for system in systems:
        for d in sysdirs(phase, system, n):
            s = load(d); seed = int(d.name.split("__s")[1])
            if s["gt"] is None:
                continue
            lags = _true_lags(s); k_true = lags[0] if len(lags) == 1 else max(lags) if lags else None
            arms = {}
            f = d / "bl_tende3" / "nw001.npz"
            if f.exists():
                z = np.load(f); arms["TENDE (published)"] = (z["M"][0], z["seconds"][0].sum() / 60)
            for arm, label in (("tende_loader", "TENDE + dataloader"), ("lagonly", "ATEMPO lag only"), ("time", "ATEMPO")):
                if (d / arm / "done.json").exists():
                    arms[label] = (np.load(d / arm / "rowwise.npz")["S"].mean(0), json.loads((d / arm / "done.json").read_text())["fit_seconds"] / 60)
            if system.startswith("reg:"):
                for arm, label in (("fixed", "per-cell sub-grid ATEMPO (paper 'TENDE')"), ("amortized", "ATEMPO lag only (paper bench)"), ("timeaxis", "ATEMPO (paper bench)")):
                    b = _bench_matrix(arm, system[4:], seed)
                    if b is not None and b[0].shape[0] >= s["K"]:
                        arms[label] = (b[0][:s["K"], :s["L"]], b[1])
            gt = s["gt"]
            for label, (M, minutes) in arms.items():
                rows.append(dict(system=system, seed=seed, arm=label, minutes=minutes,
                                 te_true=float(M[k_true - 1, 0]) if k_true else np.nan, gt_true=float(gt[k_true - 1, 0]) if k_true else np.nan,
                                 rel_err_true=(abs(M[k_true - 1, 0] - gt[k_true - 1, 0]) / max(abs(gt[k_true - 1, 0]), 1e-12)) if k_true else np.nan,
                                 profile_rmse=float(np.sqrt(((M[:, 0] - gt[:, 0]) ** 2).mean())),
                                 top1=int(top_lag(M) == lags[0]) if len(lags) == 1 else np.nan))
    return pd.DataFrame(rows)

def sparse_rows(phase="sparse", systems=None, n=10000):
    """The mask test: per (system, seed, arm), TE at the planted lag against truth, the spurious TE at the lags
    BEFORE the planted one (exactly zero in truth: nothing there is coupled), top-1, and minutes.  Arms are the
    three one-fit encodings plus published TENDE where it was run.  The l = 1 column is read throughout."""
    systems = systems or ["sparse_p0.0", "sparse_p0.5", "sparse_p0.8", "sparsepos_p0.5"]
    rows, profiles = [], []
    for system in systems:
        for d in sysdirs(phase, system, n):
            s = load(d); seed = int(d.name.split("__s")[1])
            gt = s["gt"]; m = _true_lags(s)[0]
            arms = {}
            f = d / "bl_tende3" / "nw001.npz"
            if f.exists():
                z = np.load(f); arms["TENDE (published)"] = (z["M"][0], z["seconds"][0].sum() / 60)
            for arm, label in (("tende_loader", "TENDE + dataloader"), ("lagonly", "ATEMPO lag only"), ("time", "ATEMPO")):
                if (d / arm / "done.json").exists():
                    arms[label] = (np.load(d / arm / "rowwise.npz")["S"].mean(0),
                                   json.loads((d / arm / "done.json").read_text())["fit_seconds"] / 60)
            for label, (M, minutes) in arms.items():
                te = M[m - 1, 0]; g = gt[m - 1, 0]
                rows.append(dict(system=system, p_zero=s["meta"]["p_zero"], signed=s["meta"]["signed"], seed=seed, arm=label,
                                 minutes=minutes, te_true=float(te), gt_true=float(g), rel_err_true=float(abs(te - g) / g),
                                 spurious_before=float(M[:m - 1, 0].mean()), spurious_max=float(M[:m - 1, 0].max()),
                                 top1=int(top_lag(M) == m)))
                for k in range(M.shape[0]):
                    profiles.append(dict(system=system, seed=seed, arm=label, k=k + 1, te=float(M[k, 0]), gt=float(gt[k, 0])))
    return pd.DataFrame(rows), pd.DataFrame(profiles)

def detection_rows_n(phase, system, n, nws, methods_pw, methods_once=(), arms=("time", "lagonly")):
    """detection_rows for ONE record length (sysdirs filtered by n); missing baseline window counts are skipped."""
    rows = []
    for d in sysdirs(phase, system, n):
        s = load(d); seed = int(d.name.split("__s")[1])
        for nw in nws:
            truth = np.round(truth_at_centres(s["delay_rows"], nw)).astype(int)
            win = len(s["delay"]) // nw
            for arm in arms:
                if arm in s:
                    det = np.array([top_lag(M) for M in window_mats(s[arm], nw)])
                    rows.append(dict(system=system, seed=seed, method=ARMS[arm], fit="once", win_len=win,
                                     rate=float((det == truth).mean()), abs_err=float(np.abs(det - truth).mean())))
            for m in methods_pw:
                M = baseline_mats(d, m, nw)
                if M is None:
                    continue
                ok = ~np.isnan(M[:, 0, 0])
                det = np.array([top_lag(Mw) if o else -1 for Mw, o in zip(M, ok)])
                rows.append(dict(system=system, seed=seed, method=BL_NAMES[m], fit="per window", win_len=win,
                                 rate=float((det == truth).mean()), abs_err=float(np.abs(det - truth)[ok].mean())))
            for m in methods_once:
                M = baseline_mats(d, m, 1)
                if M is None:
                    continue
                det = np.full(nw, top_lag(M[0]))
                rows.append(dict(system=system, seed=seed, method=BL_NAMES[m], fit="once", win_len=win,
                                 rate=float((det == truth).mean()), abs_err=float(np.abs(det - truth).mean())))
    return pd.DataFrame(rows, columns=["system", "seed", "method", "fit", "win_len", "rate", "abs_err"])

def ablation_tv_rows(systems=("switch", "switch_sq", "switch_sq_wk"), nws=(8, 16, 32, 64), n=8000, phase="tv"):
    """The paper's time-varying ablation (Table: lag detection accuracy = fraction of evaluation windows whose top-ranked
    lag equals the planted lag; per-window arms refit on the window's samples; fit-once arms trained on the whole
    8000-sample record) for the TENDE -> ATEMPO ladder.  Per (system, seed, arm, fit, win_len) row; average over
    systems and seeds for the table.  Published TENDE per window exists for seed 0 only (24 cells x 120 windows).
    The paper's own 'TENDE' column (per-cell sub-grid ATEMPO, refit per window) is read from
    results/synthetic/windows/wb_*.csv so the relabelled row sits beside the new ones."""
    rows = []
    for system in systems:
        for d in sysdirs(phase, system, n):
            s = load(d); seed = int(d.name.split("__s")[1])
            once = {}
            for sub, lab in (("bl_tende3", "TENDE (published)"), ("bl_tende3_timeapp", "TENDE (published) + time input [ablation]")):
                f = d / sub / "nw001.npz"
                if f.exists():
                    z = np.load(f)          # sample-aligned per-row surface S if saved, else the whole-record matrix
                    once[lab] = z["S"] if "S" in z and z["S"].ndim == 3 else z["M"][0]
            for arm, label in (("tende_loader", "TENDE + depth-sampling loader"),
                               ("tende_loader_time_append", "TENDE + loader + time input [ablation]"),
                               ("lagonly", "ATEMPO lag only"), ("time_append", "ATEMPO lag only + time input"),
                               ("time", "ATEMPO (time-conditioned)")):
                if (d / arm / "rowwise.npz").exists():
                    once[label] = np.load(d / arm / "rowwise.npz")["S"]
            for nw in nws:
                truth = np.round(truth_at_centres(s["delay_rows"], nw)).astype(int); win = n // nw
                for label, M in once.items():
                    if M.ndim == 2:                       # one matrix for the whole record: one lag for every window
                        det = np.full(nw, top_lag(M))
                    else:                                 # per-row surface: the window's rows set the expectation, no refit
                        # (the paper's protocol for its fit-once ATEMPO arms: parameters shared, expectation local)
                        det = np.array([top_lag(W) for W in window_mats(M, nw)])
                    rows.append(dict(system=system, seed=seed, arm=label, fit="once", win_len=win, n_windows=nw,
                                     rate=float((det == truth).mean()), detected=";".join(map(str, det))))
                for m, label in (("tende3", "TENDE (published)"), ("tende_loader_perwindow", "TENDE + depth-sampling loader"),
                                 ("atempo_perwindow", "ATEMPO lag only")):
                    M = baseline_mats(d, m, nw)
                    if M is None:
                        continue
                    ok = ~np.isnan(M[:, 0, 0])
                    det = np.array([top_lag(Mw) if o else -1 for Mw, o in zip(M, ok)])
                    rows.append(dict(system=system, seed=seed, arm=label, fit="per window", win_len=win, n_windows=nw,
                                     rate=float((det == truth).mean()), detected=";".join(str(k if k > 0 else 1) for k in det)))
    out = pd.DataFrame(rows)
    paper = ROOT / "results" / "synthetic" / "windows"
    if paper.exists():
        fs = sorted(paper.glob("wb_*.csv"))
        if fs:
            df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs], ignore_index=True)
            df["n_windows"] = pd.to_numeric(df.n_windows); df["rate"] = pd.to_numeric(df.rate)
            df = df[df.system.isin(systems) & df.method.isin(["TENDE", "TENDE (fit once)"]) & df.n_windows.isin(nws)]
            for (system, method, nw), q in df.groupby(["system", "method", "n_windows"]):
                detected = [v for v in q.detected.astype(str) if v and v != "nan"]
                out = pd.concat([out, pd.DataFrame([dict(system=system, seed=0, arm="per-cell sub-grid ATEMPO (paper 'TENDE')",
                                                         fit="once" if "once" in method else "per window", win_len=n // nw,
                                                         n_windows=nw, rate=float(q.rate.mean()),
                                                         detected=detected[0] if detected else "")])], ignore_index=True)
    return out


ABL_ORDER = ["TENDE (published)", "per-cell sub-grid ATEMPO (paper 'TENDE')", "TENDE + depth-sampling loader",
             "ATEMPO lag only", "TENDE (published) + time input [ablation]", "TENDE + loader + time input [ablation]",
             "ATEMPO lag only + time input", "ATEMPO (time-conditioned)"]


def ablation_tv_table(rows=None, phase="tv"):
    """Detection rate and, when surfaces/tv_forecast.py has run, forecast MSE / oracle, by window length (the paper's
    Table 3 layout).  Mean over systems, detection seeds and forecast realisations."""
    rows = ablation_tv_rows(phase=phase) if rows is None else rows
    if not len(rows):
        return pd.DataFrame()
    t = rows.groupby(["fit", "arm", "win_len"]).rate.mean().unstack("win_len")
    t = t[sorted(t.columns, reverse=True)]
    t.columns = pd.MultiIndex.from_product([["detection rate"], t.columns])
    f = R / ("ablation_tv_forecast.csv" if phase == "tv" else f"ablation_tv_forecast_{phase}.csv")
    if f.exists():
        fc = pd.read_csv(f)
        r = fc.groupby(["fit", "arm", "win_len"]).ratio.mean().unstack("win_len")
        r = r[sorted(r.columns, reverse=True)]
        r.columns = pd.MultiIndex.from_product([["forecast MSE / oracle"], r.columns])
        t = t.join(r)
    idx = [(f_, a) for f_ in ("per window", "once") for a in ABL_ORDER if (f_, a) in t.index]
    return t.loc[idx].round(2)

