<a href="https://www.mathexlab.com/software/#atempo">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MathEXLab/ATEMPO/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/MathEXLab/ATEMPO/main/assets/logo.svg" alt="ATEMPO, a MathEXLab package" height="72">
  </picture>
</a>

# ATEMPO — Amortized Transfer Entropy Model Per-lag Over-time
[![Paper](https://img.shields.io/badge/paper-ICLR%202027-blue)](https://openreview.net/forum?id=jjps5dC3ZW)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/MathEXLab/ATEMPO/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/atempo)](https://pypi.org/project/atempo/)

*A Python package that estimates transfer entropy between time series at every lag depth and every moment of a recording, from a single fit of one network.*

---

Code and experiments for *ATEMPO: Amortized Transfer Entropy Model Per-lag
Over-time* (ICLR 2027). One score network, conditioned on a per-lag encoding and on series
time, returns the whole transfer-entropy surface TE(k, l, t) by forward passes:
every source depth k, every conditioning depth l, every position t in the
recording, from a single fit.

```python
from atempo import transfer_entropy_profile, transfer_entropy_over_time

M = transfer_entropy_profile(source, target, max_k=6, max_l=3)        # (6, 3)  TE(k, l)
M_t, centres = transfer_entropy_over_time(source, target, max_k=6,    # (W, 6, 3)  TE(k, l, t)
                                          max_l=3, n_windows=8)
```

Naming: the package is `atempo` and the estimator class is `ATEMPO`. Result files use the method strings `ATEMPO`,
`ATEMPO lag only` (the lag-amortised ablation without time conditioning),
`ATEMPO lag only (per-window)` (the same, refitted per window).

Results are compared directly to TENDE: Transfer Entropy Neural Diffusion
Estimation [Galeano Muñoz et al.,(AISTATS 2026)](https://arxiv.org/abs/2510.14096), which fixes (k, l)
before training. At k = l = 1 the ATEMPO per-lag encoding collapses to the TENDE
per-variable one.

## Layout

| Path | What it is |
|---|---|
| `atempo/` | the estimator (`estimator`, `network`, `sde`, `data`), the baseline estimators (`baselines`), metrics and plotting style |
| `atempo_datasets/` | the synthetic systems with exact TE ground truth (`registry.py` is the single source of truth) |
| `experiments/synthetic.py` | driver: TE accuracy, lag detection, moving lags vs window length, forecasting from detected lags, cost |
| `experiments/mmtt.py` | driver: MMTT-Bench (planted text → series lag), all estimators, forecasting, dimension and direction checks |
| `experiments/weather5k.py` | driver: WEATHER-5K lag selection (TE profiles for every estimator, ridge scoring, iTransformer runs) |
| `experiments/` (other) | the scripts the drivers call, each documented in its docstring, and `weather5k.patch` for the benchmark repo |
| `notebooks/paper_results.ipynb` | **every table and figure in the paper**, regenerated from `results/` |
| `tests/` | unit tests (exact ground-truth values, encoding collapse at k = l = 1, estimator sanity) |
| `results/` | outputs (git-ignored), one subtree per driver: `synthetic/`, `mmtt/`, `weather5k/`; `paper_tables/` and `paper_figs/` are what the notebook writes |
| `MMTT-Bench/`, `WEATHER-5K/` | the two external benchmarks, cloned here (git-ignored) |

Systems: `flat_linear`, `flat_joint` (the TENDE paper's processes), `lag_linear_m3_d4`,
`lag_nonlin_m3_d4`, `lag_multisource`, `lag_sq_m20`, `lag_vol_m20` (stationary,
analytic TE for every (k, l) cell) and the moving-lag systems `switch`, `drift`, `null`,
`switch_sq`, `switch_sq_wk`. Estimators: ATEMPO, TENDE, NPEET, MINE, CCMI, NJEE, PCMI,
Liang-Kleeman, DTW, plus random and the benchmark default where a forecaster is involved.

## Installation

To use the estimator on your own data, install the package from PyPI:

```bash
pip install atempo          # or: uv add atempo
```

This installs `atempo` (the estimator) and `atempo_datasets` (the synthetic
benchmark systems) with their dependencies: NumPy, SciPy, PyTorch and tqdm. The
experiments, notebooks and baselines are not part of the package; to reproduce
the paper, clone this repository and follow the next section.

## Setup for reproducing the paper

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

Then, from `notebooks/`:

```bash
uv run jupyter execute --inplace paper_results.ipynb
```

which writes every LaTeX table to `results/paper_tables/` (`T_*` main text, `A_*`
appendix) and every figure to `results/paper_figs/`. Sections of the notebook map to
the paper: 1–2 TE accuracy and lag detection (Table 2), 3–4 window length and
ablation (Table 3), 5 MMTT-Bench, 6 detection rate vs forecast error (Fig. 2),
7–8 WEATHER-5K (Table 1, main figure) and the appendix tables.

## Using ATEMPO on your own data

`experiments/run_on_your_data.py` is a template: it fits one model, prints the
TE(k, l) surface and the delay profile, and runs the surrogate-null calibration
that any in-sample estimate at short lengths needs.


## Citation

ATEMPO has been accepted to ICLR 2027 ([OpenReview](https://openreview.net/forum?id=jjps5dC3ZW),
[arXiv:2610.36536](https://arxiv.org/abs/2610.36536)). Until the proceedings entry is
available, please cite the preprint:

```bibtex
@article{andrews2026atempo,
  title   = {ATEMPO: Amortized Transfer Entropy Model Per-lag Over-Time},
  author  = {Andrews, Emma and Kontras, Konstantinos and Ong, Keane and De Vos, Maarten and Mengaldo, Gianmarco},
  journal = {arXiv preprint arXiv:2610.36536},
  year    = {2026}
}
```

## License

The code in this repository is released under the [MIT License](https://github.com/MathEXLab/ATEMPO/blob/main/LICENSE).
The [paper](https://arxiv.org/abs/2610.36536) itself is distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is not covered by the MIT License.
