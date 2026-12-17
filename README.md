# ATEMPO — Amortized Transfer Entropy Model Per-lag Over-time

Code and experiments for *ATEMPO: Amortized Transfer Entropy Model Per-lag
Over-time*. One score network, conditioned on a per-lag encoding and on series
time, returns the whole transfer-entropy surface TE(k, l, t) by forward passes:
every source depth k, every conditioning depth l, every position t in the
recording, from a single fit.

ATEMPO extends [Galeano Muñoz et al., *TENDE: Transfer Entropy Neural Diffusion
Estimation* (AISTATS 2026)](https://arxiv.org/abs/2510.14096), which fixes (k, l)
before training. At k = l = 1 the per-lag encoding collapses to the original
per-variable one, so the base case reproduces the published method.

```python
from atempo import transfer_entropy_profile, transfer_entropy_over_time

M = transfer_entropy_profile(source, target, max_k=6, max_l=3)        # (6, 3)  TE(k, l)
M_t, centres = transfer_entropy_over_time(source, target, max_k=6,    # (W, 6, 3)  TE(k, l, t)
                                          max_l=3, n_windows=8)
```

Naming: the package is `atempo` and the estimator class is `ATEMPO` (`TENDE` is the
per-cell method of the original paper). Result files use the method strings `ATEMPO`,
`ATEMPO lag only` (the lag-amortised ablation without time conditioning),
`ATEMPO lag only (per-window)` (the same, refitted per window) and `TENDE`.

## Layout

| Path | What it is |
|---|---|
| `atempo/` | the estimator (`estimator`, `network`, `sde`, `data`), the baseline estimators (`baselines`), metrics and plotting style |
| `atempo_datasets/` | the synthetic systems with exact TE ground truth (`registry.py` is the single source of truth) |
| `experiments/synthetic.py` | driver: TE accuracy, lag detection, moving lags vs window length, forecasting from detected lags, cost |
| `experiments/mmtt.py` | driver: MMTT-Bench (planted text → series lag), all estimators, forecasting, dimension and direction checks |
| `experiments/weather5k.py` | driver: WEATHER-5K lag selection (TE profiles for every estimator, ridge scoring, iTransformer runs) |
| `experiments/` (other) | the scripts the drivers call, each documented in its docstring, and `weather5k.patch` for the benchmark repo |
| `experiments/nlb/` | Neural Latents Benchmark lag selection (Table 2 right, Table 19): data prep, ATEMPO fits, ridge decoding, and every baseline estimator on the same tasks (`t2_real_baselines.py`, `t2_bootstrap_se.py`) |
| `experiments/varsel/` | variable selection against ChronoEpilogi and GroupLasso on five panels (Table 20, Fig. 5) |
| `experiments/surfaces/` | appendix J: stationary suite with exact TE, time-varying ladder, TENDE-vs-ATEMPO arms, mask test, held-out continuation (Tables 21–24, 26–29); `readouts.py` is what the notebook imports |
| `experiments/w5k_seasonal_sets.py`, `w5k_future_year.py`, `w5k_future_score.py` | WEATHER-5K lag sets scored on the held-out year 2023 (Table 25) |
| `experiments/w5k_chronos.py` | zero-shot Chronos-2 on masked lag sets (Table 17) |
| `notebooks/paper_results.ipynb` | **every table and figure in the paper**, regenerated from `results/` |
| `tests/` | unit tests (exact ground-truth values, encoding collapse at k = l = 1, estimator sanity) |


Systems: `flat_linear`, `flat_joint` (the TENDE paper's processes), `lag_linear_m3_d4`,
`lag_nonlin_m3_d4`, `lag_multisource`, `lag_sq_m20`, `lag_vol_m20` (stationary,
analytic TE for every (k, l) cell) and the moving-lag systems `switch`, `drift`, `null`,
`switch_sq`, `switch_sq_wk`. Estimators: ATEMPO, TENDE, NPEET, MINE, CCMI, NJEE, PCMI,
Liang-Kleeman, DTW, plus random and the benchmark default where a forecaster is involved.

## Setup

```bash
uv venv && uv sync                                  # Python 3.12, torch < 2.9 (CUDA 12.8 driver)
git clone https://github.com/dkornai/TE_datasim.git
git clone https://github.com/MathEXLab/MMTT-Bench.git                  # text + time-series benchmark
git clone https://github.com/taohan10200/WEATHER-5K.git                 # benchmark code; put its data under WEATHER-5K/WEATHER-5K/
git -C WEATHER-5K apply ../experiments/weather5k.patch                  # lag-set / station-subset hooks, --seed flag
uv run pytest tests -q                              # ~10 min on one GPU
```

WEATHER-5K's data is not in its repo: download the pre-processed archive linked from
its README (OneDrive) and unzip it so the station CSVs sit at
`WEATHER-5K/WEATHER-5K/global_weather_stations/`. The patch adds the `W5K_LAG_SET`
and `W5K_STATION_LIST` environment hooks that `experiments/w5k_itrans_arm.sh` uses to
train iTransformer on a chosen lag set and station subset, and a `--seed` flag.

## Reproducing the paper

Each driver is resumable (finished shards, pairs and runs are skipped) and takes
`--gpus`. Approximate wall-clock on four RTX 4090s:

```bash
uv run python experiments/synthetic.py all --gpus 0 1 2 3     # ~2 days (TENDE's per-cell fits dominate)
uv run python experiments/mmtt.py      all --gpus 0 1 2 3     # ~6 h
uv run python experiments/weather5k.py all --gpus 0 1 2 3     # ~3 days (TE profiles ~1 day, iTransformer arms ~2 days)
```

The appendix experiments are separate scripts, each resumable and documented in its docstring:

```bash
# NLB lag selection (Table 2 right, Table 19); the *_prep.py scripts need an environment with pynwb
uv run python experiments/nlb/nlb_subset.py --gpus 0 1 2 && uv run python experiments/nlb/nlb_decode.py
uv run python experiments/nlb/mcmaze_atempo.py --gpus 0 1 2 3 && uv run python experiments/nlb/mcmaze_decode.py
bash experiments/nlb/t2_real_run.sh && bash experiments/nlb/t2_tende_run.sh && uv run python experiments/nlb/t2_bootstrap_se.py
# variable selection (Table 20, Fig. 5); vsf_ce.py runs inside a ChronoEpilogi environment
uv run python experiments/varsel/vsf_atempo.py --gpus 0 1 2 3 --per-gpu 3 && uv run python experiments/varsel/vsf_eval.py
# appendix J synthetic suites
# (phases are listed in experiments/surfaces/inventory.py; --dry-run shows what is pending)
uv run python -m experiments.surfaces.run --phases e1 e1_baselines --gpus 0 1 2 3 --per-gpu 2                # Tables 21-24
uv run python -m experiments.surfaces.run --phases ladder_L2 --gpus 0 1 2 3 --per-gpu 2                      # Table 27
uv run python -m experiments.surfaces.run --phases sparse sparse_pub --gpus 0 1 2 3 --per-gpu 2              # Table 28
uv run python -m experiments.surfaces.run --phases tv tv_baselines drift_neural drift_lin8k drift_cheap_fill --gpus 0 1 2 3 --per-gpu 2   # Table 29
uv run python experiments/surfaces/tv_forecast.py tv_L2        # forecast half of Table 27
uv run python -m experiments.surfaces.continuation             # Table 26 (reads the saved `tv` models)
# WEATHER-5K held-out year (Table 25)
uv run python experiments/w5k_seasonal_sets.py
uv run python experiments/w5k_future_year.py --shard 0/4 && uv run python experiments/w5k_future_year.py --summary
uv run python experiments/w5k_future_score.py
```

Then, from `notebooks/`:

```bash
uv run jupyter execute --inplace paper_results.ipynb
```

which writes every LaTeX table to `results/paper_tables/` (`T_*` main text, `A_*`
appendix) and every figure to `results/paper_figs/`. Sections of the notebook map to
the paper and are headed by the table or figure they produce: Tables 1–3 and
Figures 1–4 (main text), then Tables 5–29 and Figure 5 in appendix order.

## Using ATEMPO on your own data

`experiments/run_on_your_data.py` is a template: it fits one model, prints the
TE(k, l) surface and the delay profile, and runs the surrogate-null calibration
that any in-sample estimate at short lengths needs.
