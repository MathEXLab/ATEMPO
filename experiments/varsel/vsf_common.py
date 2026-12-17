"""Full-pool variable selection on ChronoEpilogi's problems (NeurIPS 2024): Traffic and Electricity under their
`*_long` settings (fit on the first 70%, test on the last 30%), METR-LA under their `metr-la` setting (holdout ratio
0.8, i.e. fit on the first 20%, test on the rest). Targets = default_rng(0).choice(V, 10, replace=False,
shuffle=False), their sampling rule. One step ahead; candidates = ALL other series; W lags per series; data
standardised on the training part. Zeros in METR-LA (sensor dropouts) are kept as values, as in their loader.
"""
from __future__ import annotations
import gzip
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results" / "varsel_full"
DATASETS = {"traffic": 862, "electricity": 321, "metr-la": 207, "solar": 137, "pems-bay": 325}
# traffic/electricity/solar: their *_long settings (holdout 0.3); metr-la/pems-bay: their holdout 0.8 ("like original")
TRAIN_FRAC = {"traffic": 0.7, "electricity": 0.7, "metr-la": 0.2, "solar": 0.7, "pems-bay": 0.2}
W, H = 24, 1


def targets(ds):
    return sorted(np.random.default_rng(0).choice(np.arange(DATASETS[ds]), size=10, replace=False, shuffle=False).tolist())


def n_train(T, ds):
    return int(TRAIN_FRAC[ds] * T)


def load(ds):
    cache = RESULTS / f"{ds}_std.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    if ds in ("metr-la", "pems-bay"):
        import pandas as pd
        f = ROOT / "data" / ("METR-LA.csv" if ds == "metr-la" else "PEMS-BAY.csv")
        D = pd.read_csv(f, index_col=0).to_numpy(dtype=np.float64)
        if D.shape[1] == DATASETS[ds] + 1:          # a second leading non-sensor column
            D = D[:, 1:]
    elif ds == "solar":
        with gzip.open(ROOT / "data" / "lstnet" / "solar_AL.txt.gz", "rt") as f:
            D = np.loadtxt(f, delimiter=",")
    else:
        with gzip.open(ROOT / "data" / "lstnet" / f"{ds}.txt.gz", "rt") as f:
            D = np.loadtxt(f, delimiter=",")
    assert D.shape[1] == DATASETS[ds], (ds, D.shape)
    ntr = n_train(len(D), ds)
    D = ((D - D[:ntr].mean(0)) / (D[:ntr].std(0) + 1e-8)).astype(np.float32)
    RESULTS.mkdir(parents=True, exist_ok=True); np.save(cache, D)
    return np.load(cache, mmap_mode="r")


def candidates(ds, t):
    return [v for v in range(DATASETS[ds]) if v != t]


def corr_order(D, t, ds):
    ntr = n_train(len(D), ds); X = np.asarray(D[:ntr]); y = X[:, t]
    c = (X - X.mean(0)).T @ (y - y.mean()) / (len(y) * X.std(0) * y.std() + 1e-12); c[t] = -np.inf
    return [int(v) for v in np.argsort(-c) if v != t]
