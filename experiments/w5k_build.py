"""Cache a station subsample of WEATHER-5K as one array, for fast feature tests.

The benchmark trains ONE model across all 5,672 stations and reports error in
original units, averaged over the whole 1..pred_len horizon (utils/metrics.py
is a plain mean over every element). This script keeps that structure but on a
station subsample, so a linear model can be refit in seconds per feature set.

Splits follow data_provider/station_dataset.py exactly:
    train 2014-2021, val 2022, test 2023.

    python experiments/w5k_build.py --stations 300
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("WEATHER-5K/WEATHER-5K")
VARS = ["TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stations", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--box", type=float, nargs=4, default=None,
                   metavar=("LAT0", "LAT1", "LON0", "LON1"),
                   help="keep stations inside this lat/lon box")
    p.add_argument("--tag", default=None)
    p.add_argument("--exclude", type=Path, default=None,
                   help="npz whose `names` are held out of the draw")
    p.add_argument("--out", type=Path, default=Path("results/weather5k"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    files = sorted((ROOT / "global_weather_stations").glob("*.csv"))
    if a.box:
        # A dense regional network instead of a global scatter. Cross-station
        # advection needs neighbours close enough that the transport lag lands
        # inside the lag grid: 31 km at 10 m/s is ~1 h, 300 km is ~8 h.
        import json
        la0, la1, lo0, lo1 = a.box
        meta = json.load(open(ROOT / "meta_info.json"))
        keep = {k for k, v in meta.items()
                if la0 <= v["latitude"] < la1 and lo0 <= v["longitude"] < lo1}
        files = [f for f in files if f.name in keep]
        print(f"box {a.box}: {len(files)} stations")
    else:
        if a.exclude:
            # A disjoint draw, for testing whether a lag set chosen on one set of
            # stations transfers to stations it was not selected on.
            seen = set(np.load(a.exclude)["names"].tolist())
            files = [f for f in files if f.stem not in seen]
            print(f"excluding {len(seen)} stations -> {len(files)} candidates")
        rng = np.random.default_rng(a.seed)
        pick = rng.choice(len(files), size=min(a.stations, len(files)), replace=False)
        files = [files[i] for i in sorted(pick)]

    data, meta, hours = [], [], None
    for i, f in enumerate(files):
        df = pd.read_csv(f, usecols=["DATE", "LATITUDE", "LONGITUDE"] + VARS)
        if hours is None:
            d = pd.to_datetime(df.DATE)
            hours = np.stack([d.dt.year.values, d.dt.dayofyear.values,
                              d.dt.hour.values], 1).astype(np.int16)
        if len(df) != len(hours):
            print(f"  skip {f.name}: {len(df)} rows != {len(hours)}", flush=True)
            continue
        data.append(df[VARS].to_numpy(np.float32))
        meta.append([df.LATITUDE.iloc[0], df.LONGITUDE.iloc[0]])
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)

    X = np.stack(data)                      # (S, T, 5)
    tag = a.tag or str(a.stations)
    np.savez_compressed(a.out / f"stations_{tag}.npz", data=X,
                        meta=np.array(meta, np.float32), time=hours,
                        names=np.array([f.stem for f in files[:len(data)]]))
    print(f"{X.shape} stations x hours x vars -> {a.out}/stations_{tag}.npz")
    # The same station ids as a plain list, read by WEATHER-5K/data_provider/
    # station_dataset.py (W5K_STATION_LIST) so the iTransformer arms train on
    # exactly these stations. See experiments/w5k_itrans_arm.sh.
    (Path("WEATHER-5K") / f"stations_{tag}.txt").write_text(
        "\n".join(f.stem for f in files[:len(data)]) + "\n")
    print("non-finite per var:", np.isnan(X).sum(axis=(0, 1)))


if __name__ == "__main__":
    main()
