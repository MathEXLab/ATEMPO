"""Comment 2 on real data: lag recovery in the FUTURE on WEATHER-5K.

The day-of-year-conditioned models of results/weather5k/te_h256 were fitted on 2014-2021 (300 stations).
Here the 2023 test year is the held-out future. For every ordered variable pair:
  train          the TE(k) profile recovered on the training years (saved global column, l = 24)
  future_model   the training-year model read on 2023 rows at their own day of year (no refit; the phase
                 axis puts a future year inside the trained range); rows standardised per station with
                 2014-2021 statistics, then with the model's own training statistics
  future_fresh   a new ATEMPO fit on the 2023 rows only (what the future actually contains; in-sample for 2023)
plus the four per-quarter profiles of each. Writes one npz per pair; `--summary` then compares profiles
(Spearman of the clipped gains), the pooled top-48 lag sets (Jaccard) and their ridge scores on 2023.

    uv run python experiments/w5k_future_year.py --shard 0/4     # one per GPU
    uv run python experiments/w5k_future_year.py --summary
"""
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from atempo.estimator import ATEMPO, _EMA, build_lag_encoding, encoding_dim, build_te_windows  # noqa: E402
from atempo.network import ScoreNet                                                            # noqa: E402
from experiments.surfaces.harness import rowwise_integrand                                 # noqa: E402

VARS = ["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP"]
TE_DIR = ROOT / "results/weather5k/te_h256"
NPZ = ROOT / "results/weather5k/stations_300.npz"
OUT = ROOT / "results/w5k_future"; OUT.mkdir(parents=True, exist_ok=True)
K, L, N_SAMPLES, EPOCHS, L_READ = 336, 24, 16000, 300, 24
CFG = json.load(open(TE_DIR / "config.json"))
assert CFG["max_k"] == K and CFG["max_l"] == L and CFG["n_samples"] == N_SAMPLES


def load_te_model(path, Y, X, Z, device):
    p = torch.load(path, map_location="cpu", weights_only=False)
    hidden = p.get("hidden") or None
    m = ATEMPO(epochs=p.get("epochs", EPOCHS), seed=0, series_time=True, hidden=hidden, device=device)
    m._norm = {k: (np.asarray(v[0]), np.asarray(v[1])) for k, v in p["norm"].items()}
    m._data = (m._apply_standardize("Y", Y), m._apply_standardize("X", X), m._apply_standardize("Z", Z))
    m._K, m._L, m._nx, m._nyz = p["K"], p["L"], 1, 1
    kls = [(kk, ll) for kk in range(0, K + 1) for ll in range(1, L + 1)]
    m._task_encs = torch.tensor([build_lag_encoding(kk, ll, K, L, m.encoding) for kk, ll in kls], device=device)
    m._task_kl = torch.tensor(kls, device=device, dtype=torch.long)
    if hidden is None:
        hidden = 64 if 1 + K + L <= 10 else (128 if 1 + K + L <= 50 else 256)
    m.net = ScoreNet(1, K, L, hidden=hidden, n_blocks=m.n_blocks, time_dim=m.time_dim,
                     enc_dim=encoding_dim(K, L, m.encoding), series_time=True, series_scale=m.series_scale).to(device)
    m.ema = _EMA(m.net, m.ema_decay); m.ema.shadow.load_state_dict(p["state"])
    return m


def rows_for_year(X, TIM, year, i, j, rng, train_rows):
    """Pooled per-station windows for `year`, standardised per station with the TRAIN years' statistics,
    sorted by day of year; subsampled to N_SAMPLES like the training fit."""
    rows = np.where(TIM[:, 0] == year)[0]
    tnorm = (TIM[rows, 1].astype(np.float64) - 1) / 365.0
    S = X.shape[0]; per = max(1, N_SAMPLES // S)
    Ys, Xs, Zs, Ts = [], [], [], []
    for s in range(S):
        src_tr, tgt_tr = X[s, train_rows, i].astype(np.float64), X[s, train_rows, j].astype(np.float64)
        src = (X[s, rows, i] - src_tr.mean()) / (src_tr.std() + 1e-9)
        tgt = (X[s, rows, j] - tgt_tr.mean()) / (tgt_tr.std() + 1e-9)
        Y, Xp, Zp = build_te_windows(src, tgt, k=K, l=L)
        t = tnorm[len(tnorm) - len(Y):]
        if len(Y) > per:
            sel = rng.choice(len(Y), size=per, replace=False); Y, Xp, Zp, t = Y[sel], Xp[sel], Zp[sel], t[sel]
        Ys.append(Y); Xs.append(Xp); Zs.append(Zp); Ts.append(t)
    Y, Xp, Zp, t = (np.concatenate(a) for a in (Ys, Xs, Zs, Ts))
    o = np.argsort(t, kind="stable")
    return Y[o], Xp[o], Zp[o], t[o]


def profiles(m, t, mc=10):
    """TE(k, l=24) over all rows and per day-of-year quarter, from the per-row integrand at each row's own time."""
    S = rowwise_integrand(m, ls=[L_READ], mc=mc, seed=0)[:, :, 0]          # (rows, K)
    q = np.minimum((t * 4).astype(int), 3)
    return S.mean(0), np.stack([S[q == w].mean(0) for w in range(4)])


def run(shard):
    si, ns = (int(v) for v in shard.split("/"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(NPZ); X, TIM = z["data"], z["time"]
    train_rows = np.where(TIM[:, 0] <= 2021)[0]
    pairs = [(i, j) for i in range(5) for j in range(5)][si::ns]
    for i, j in pairs:
        out = OUT / f"future_{VARS[i]}_to_{VARS[j]}.npz"
        if out.exists():
            print("skip", out.name); continue
        t0 = time.time()
        rng = np.random.default_rng(2023)
        Y, Xp, Zp, t = rows_for_year(X, TIM, 2023, i, j, rng, train_rows)
        # the training-year model: the saved one where it exists (2 of 25 pairs), otherwise refitted here on
        # exactly the training rows of the original fit (w5k_te.pooled_windows, seed 0) and saved
        saved = TE_DIR / f"model_{VARS[i]}_to_{VARS[j]}.pt"
        mine = OUT / f"model_train_{VARS[i]}_to_{VARS[j]}.pt"
        if saved.exists():
            m = load_te_model(saved, Y, Xp, Zp, device); src_model = "saved"
        elif mine.exists():
            m = load_te_model(mine, Y, Xp, Zp, device); src_model = "refit (cached)"
        else:
            from w5k_te import pooled_windows
            tn_tr = (TIM[train_rows, 1].astype(np.float64) - 1) / 365.0
            Ytr, Xtr, Ztr, ttr = pooled_windows(X, train_rows, tn_tr, i, j, K, L, N_SAMPLES, np.random.default_rng(CFG["seed"]))
            torch.manual_seed(CFG["seed"])
            m = ATEMPO(epochs=EPOCHS, seed=CFG["seed"], series_time=True, device=device)
            m.fit(Ytr, Xtr, Ztr, k=K, l=L, t_series=ttr.astype(np.float32))
            torch.save({"state": m.ema.shadow.state_dict(), "K": K, "L": L, "norm": m._norm, "hidden": 0, "epochs": EPOCHS}, mine)
            print(f"  refitted the training-year model for {VARS[i]}->{VARS[j]} ({time.time() - t0:.0f}s)", flush=True)
            m = load_te_model(mine, Y, Xp, Zp, device); src_model = "refit"
        m._t_series = torch.tensor(t, dtype=torch.float32, device=device)
        fm_glob, fm_seas = profiles(m, t)
        del m; torch.cuda.empty_cache()
        torch.manual_seed(0)
        mf = ATEMPO(epochs=EPOCHS, seed=0, series_time=True, device=device)
        mf.fit(Y, Xp, Zp, k=K, l=L, t_series=t.astype(np.float32))
        ff_glob, ff_seas = profiles(mf, t)
        tr = np.load(TE_DIR / f"te_{VARS[i]}_to_{VARS[j]}.npz")
        np.savez(out, train=tr["global_kl"][:, 3], train_seasonal=tr["seasonal_k"],
                 future_model=fm_glob, future_model_seasonal=fm_seas,
                 future_fresh=ff_glob, future_fresh_seasonal=ff_seas, n_rows=len(Y), seconds=time.time() - t0, train_model=src_model)
        print(f"{VARS[i]}->{VARS[j]}  n={len(Y)}  TE(K): train {tr['global_kl'][-1, 3]:.3f}  future/model {fm_glob[-1]:.3f}  "
              f"future/fresh {ff_glob[-1]:.3f}   {time.time() - t0:.0f}s", flush=True)


def summary():
    import pandas as pd
    from scipy.stats import spearmanr
    from w5k_core import pick
    files = sorted(glob.glob(str(OUT / "future_*_to_*.npz")))
    keys = ["train", "future_model", "future_fresh"]
    def prof(key):
        tot, n = np.zeros(K), 0
        for f in files:
            g = np.clip(np.diff(np.load(f)[key], prepend=0.0), 0, None)
            if g.sum() > 0: tot += g / g.sum(); n += 1
        return tot / n
    P = {k: prof(k) for k in keys}; sets = {k: pick(P[k], 48) for k in keys}
    rows = []
    for f in files:
        z = np.load(f); pair = Path(f).stem[7:]
        g = {k: np.clip(np.diff(z[k], prepend=0.0), 0, None) for k in keys}
        rows.append(dict(pair=pair, te_train=z["train"][-1], te_future_model=z["future_model"][-1], te_future_fresh=z["future_fresh"][-1],
                         rho_train_vs_future_model=spearmanr(g["train"], g["future_model"])[0],
                         rho_train_vs_future_fresh=spearmanr(g["train"], g["future_fresh"])[0],
                         rho_future_model_vs_fresh=spearmanr(g["future_model"], g["future_fresh"])[0]))
    df = pd.DataFrame(rows); df.to_csv(OUT / "pairs.csv", index=False)
    print(df.round(3).to_string())
    print("\npooled top-48 sets, Jaccard:")
    for a in keys:
        print(f"  {a:13s}", [round(len(set(sets[a]) & set(sets[b])) / len(set(sets[a]) | set(sets[b])), 2) for b in keys])
    json.dump({k: [int(x) for x in v] for k, v in sets.items()}, open(OUT / "sets.json", "w"), indent=1)
    print("sets written to", OUT / "sets.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", default="0/1"); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a.shard)
