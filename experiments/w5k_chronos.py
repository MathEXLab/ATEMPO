"""Zero-shot Chronos-2 on the WEATHER-5K test year, scored exactly like the trained arms.

The benchmark's test loader is replayed (same 300-station subset, same 2023 origins, same
StandardScaler, same MultiMetricsCalculator / SEDI percentiles), the 5 variables of a station
are forecast jointly as one multivariate Chronos-2 input, and a metric.csv is written to a
checkpoint-style folder so notebooks/paper_results.ipynb (collect_runs) picks it up as model
"Chronos2". Two presentations of a lag set are possible:

  --arm recent336          the full contiguous 336 h context (no lag set)
  --arm atempo48 --mode mask   336 h context with the unselected hours set to NaN, which
                           Chronos-2 treats as missing (the foundation-model analogue of the
                           zero-filled window the trained models get under MODE=mask)
  --arm recent48           a 48 h context (the benchmark default window)

    ARM=... python experiments/w5k_chronos.py --arm atempo48 --mode mask --gpu 2 [--origin_stride 1]

--origin_stride k scores every k-th forecast origin (1 = the full test set, 2.48M samples).
Lag sets come from experiments/w5k_itrans_arm.sh so the arms are identical to the trained ones.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
W5K = ROOT / "WEATHER-5K"
ARM_SH = ROOT / "experiments" / "w5k_itrans_arm.sh"
VARS = ["Temperature", "Dewpoint Temperature", "Wind Angle", "Wind Rate", "Sea-level Pressure"]


def lag_set(arm: str) -> list[int] | None:
    if arm.startswith("recent"):
        return None
    m = re.search(rf"^{arm.upper()}=\"([0-9 ]+)\"", ARM_SH.read_text(), re.M)
    if not m:
        raise SystemExit(f"arm {arm} not found in {ARM_SH}")
    return sorted(int(x) for x in m.group(1).split())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True)
    p.add_argument("--mode", choices=["mask"], default=None, help="mask: NaN at unselected hours of a 336 h context")
    p.add_argument("--model", default="amazon/chronos-2")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch", type=int, default=2048, help="samples per loader batch (each is a 5-variate series)")
    p.add_argument("--origin_stride", type=int, default=1)
    p.add_argument("--stations", default="300", choices=["300", "all"])
    p.add_argument("--limit_batches", type=int, default=0, help="debug: stop after this many batches")
    a = p.parse_args()

    lags = lag_set(a.arm)
    if a.arm.startswith("recent"):
        seq_len = int(a.arm[len("recent"):])
    else:
        seq_len = 336 if a.mode == "mask" else None
        if seq_len is None:
            raise SystemExit("a lag-set arm needs --mode mask: Chronos assumes evenly spaced inputs, so gathered lags are not meaningful")
    os.chdir(W5K)
    sys.path.insert(0, str(W5K))
    os.environ.pop("W5K_LAG_SET", None); os.environ.pop("W5K_LAG_MODE", None)
    if a.stations == "300":
        os.environ["W5K_STATION_LIST"] = "stations_300.txt"
    else:
        os.environ.pop("W5K_STATION_LIST", None)
    from data_provider.station_dataset import Dataset_Weather_Stations
    from utils.metrics import MultiMetricsCalculator, Overall_Metrics
    from chronos import Chronos2Pipeline

    ds = Dataset_Weather_Stations(root_path="./WEATHER-5K", flag="test", size=[seq_len, 24, 168], features="M",
                                  target="TMP", scale=True, timeenc=1, freq="h")
    keep = None
    if lags is not None:
        keep = np.zeros(seq_len, bool)
        keep[[seq_len - l for l in lags]] = True
        print(f"mask mode: {keep.sum()} of {seq_len} hours observed, rest NaN")

    dev = torch.device(f"cuda:{a.gpu}")
    pipe = Chronos2Pipeline.from_pretrained(a.model, device_map=dev, dtype=torch.bfloat16)

    n = len(ds)
    # replay the test sampler: station-major order, every origin; the loader's batches are
    # just consecutive index blocks
    idx_all = np.arange(n)
    if a.origin_stride > 1:
        idx_all = idx_all[(idx_all % ds.num_timestamp_input) % a.origin_stride == 0]
    metric_multi, metric_overall = MultiMetricsCalculator(), Overall_Metrics()
    t0 = time.time(); done = 0
    nb = (len(idx_all) + a.batch - 1) // a.batch
    for bi in range(nb):
        if a.limit_batches and bi >= a.limit_batches:
            break
        idx = idx_all[bi * a.batch:(bi + 1) * a.batch]
        seq_x, seq_y, _, _, percentile = ds[idx]                      # seq_x (B, L, 5) scaled
        ctx = np.ascontiguousarray(seq_x.transpose(0, 2, 1)).astype(np.float32)   # (B, 5, L)
        if keep is not None:
            ctx[:, :, ~keep] = np.nan
        with torch.no_grad():
            _, mean = pipe.predict_quantiles(torch.from_numpy(ctx), prediction_length=168,
                                             quantile_levels=[0.5], batch_size=128)
        pred = torch.stack(mean).float().cpu().numpy().transpose(0, 2, 1)       # (B, 168, 5)
        true = seq_y[:, -168:, :]
        shape = pred.shape
        pred = ds.inverse_transform(pred.reshape(-1, 5)).reshape(shape)
        true = ds.inverse_transform(true.reshape(-1, 5)).reshape(shape)
        metric_multi.update(pred, true, torch.from_numpy(percentile))
        metric_overall.update(pred, true)
        done += len(idx)
        if bi % 20 == 0:
            el = time.time() - t0
            print(f"batch {bi}/{nb}  {done} samples  {done/el:.0f}/s  eta {el/(bi+1)*(nb-bi-1)/60:.0f} min", flush=True)
    avg_mae, avg_mse, sedi = metric_multi.get_metrics()
    mae, mse, rmse, mape, mspe = metric_overall.get_metrics()
    df = pd.DataFrame({"Variable": VARS, "MAE": avg_mae.tolist(), "MSE": avg_mse.tolist(),
                       "SEDI_99.5": sedi[0].tolist(), "SEDI_98": sedi[1].tolist(), "SEDI_95": sedi[2].tolist(),
                       "SEDI_90": sedi[3].tolist(), "all": [mae, mse, rmse, mape, mspe]})
    print(df)
    tag = a.model.split("/")[-1].replace("-", "").replace("_", "")      # chronos2
    name = "Chronos2" if tag == "chronos2" else "Chronos" + tag
    pfx = "w5kmask" if a.mode == "mask" else "w5kgrid"
    if a.stations == "all":
        pfx = "w5kall"
    mid = f"{pfx}_{a.arm}" + (f"_os{a.origin_stride}" if a.origin_stride > 1 else "")
    out = W5K / "checkpoints" / f"global_forecast_{name}_{mid}_Global_Weather_Station_ftM_sl{seq_len}_ll24_pl168_dm0_nh0_el0_dl0_df0_fc0_ebtimeF_dtTrue_Exp_0"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "metric.csv", index=False)
    (out / "train.log").write_text(f"zero-shot {a.model}; arm {a.arm}; mode {a.mode}; samples {done}; origin_stride {a.origin_stride}; {time.time()-t0:.0f}s\n")
    print("->", out / "metric.csv")


if __name__ == "__main__":
    main()
