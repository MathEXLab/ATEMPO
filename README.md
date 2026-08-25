# TENDE — transfer entropy over a matrix of lags

Score-based transfer entropy estimation, extended so that **one trained
diffusion model answers TE(k, l) for a whole grid of lags** instead of a
single pair.

Implementation of [Galeano Muñoz et al., *TENDE: Transfer Entropy Neural
Diffusion Estimation* (AISTATS 2026)](https://arxiv.org/abs/2510.14096), plus
lag amortization — the extension the paper lists as future work.

```python
from tende import transfer_entropy_profile
M = transfer_entropy_profile(source, target, max_k=6, max_l=3)   # (6, 3) matrix
```

At `k = l = 1` the estimator is provably identical to the published method
(the per-lag encoding collapses to the original per-variable one), so the base
case reproduces the paper and everything above it is the extension.

## Layout

| Path | What lives there |
|---|---|
| `tende/` | **the estimator** — training and evaluating TE matrices |
| `tende_datasets/` | **data generation** — benchmark systems with analytic ground truth |
| `experiments/` | scripts to run the benchmark and produce result CSVs |
| `experiments/run_on_your_data.py` | **start here for your own data** — detection + surrogate null |
| `notebooks/` | `results.ipynb` — summaries and figures, reads the CSVs only |
| `tests/` | unit + end-to-end tests (22, ~9 min on GPU) |
| `archive/` | superseded pre-restructure work — nothing live depends on it |

Inside `tende/`: `estimator` (the `TENDE` class and entry points), `network`
(amortized score network), `sde` (variance-preserving SDE), `metrics` (matrix
characterizations), `baselines` (competing estimators), `viz` (plot
primitives).

## Running it on your own data

This is the path most people want. You need two arrays of equal length sampled
on the same clock; they can be 1-D or `(T, d)`.

```bash
python experiments/run_on_your_data.py --npz mydata.npz --src x --tgt y --max-k 10
```

That fits one amortized model, reads the whole `TE(k, l)` surface off it,
reports the detected lag, and — importantly — **calibrates against a surrogate
null** built by circularly shifting the source. Copy the script and edit it;
it is a template, not a library.

The estimator itself is three lines:

```python
from tende import transfer_entropy_profile
from tende.metrics import marginal_gains, detect_lags

M = transfer_entropy_profile(source, target, max_k=10, max_l=3)  # (10, 3)
lag = int(marginal_gains(M).mean(axis=1).argmax()) + 1           # detected lag
```

Use **marginal gains**, not `M` itself: `TE(k)` is non-decreasing in `k`, so its
argmax is meaningless — the gain `TE(k) − TE(k−1)` is what localizes the delay.

### Things that will bite you

These are all measured on this repo's benchmarks, not guesses. The script warns
about the first two automatically.

| | |
|---|---|
| **Length** | Detection needs **N ≳ 1500**. Below ~500 it fails no matter how strong the coupling — the constraint is fitting the score network, not the information in the window. There is no coupling×length trade-off that rescues a short series. |
| **`max_k`** | Must exceed the delay you are hunting. If the detected lag comes back *equal to* `max_k`, that is the estimator saying "off the end of the grid" — raise it and re-run. |
| **Dimension** | Source features scale as `max_k × d`. Detection degraded 1.00 → 0.75 → 0.33 as an embedding went 4 → 8 → 16 dims, because the null floor rises faster than the signal. A *downstream* model can use far more dimensions than the estimator can; do not assume one choice serves both. |
| **Discrete data** | The estimator assumes continuous densities. Quantised or count data breaks it — add small dither and say that you did. |
| **The null is not zero** | In-sample estimation manufactures TE on independent data. Always quote TE relative to a surrogate null for *your* pair at *your* length. `p` can never fall below `1/(1+n_surrogates)`, so use ≥19. |
| **Under-training** | A cheap 60-epoch run once ranked the null *above* the true signal; at 400 the ordering was correct and decisive. Do not economise on epochs. |
| **Direction** | `TE(X→Y)` vs `TE(Y→X)` is *not* a reliable direction test when the series differ in marginals or self-predictability — they sit on different floors and you end up comparing the floors. If you can shift one series by a known amount, use `tende.metrics.shift_equivariance`: whichever direction's detected lag *tracks* the shift is the one the shift acts on. |

### Adding a benchmark system

Only needed if your system has **analytic ground truth** and you want it scored
cell-by-cell against the estimate. Add an entry to `tende_datasets/registry.py`:

```python
add("my_system", "one-line description", "linear", [3],   # name, desc, family, true lags
    sim,          # (n, seed) -> (src, tgt), with TE_{src->tgt} the causal direction
    gt,           # (k, l) -> float, exact TE
    reverse_gt)   # (k, l) -> float for the other direction, or `zero`
```

Everything downstream — benchmarks, analysis, notebooks — reads the registry,
so nothing else needs changing. For data with no ground truth, skip this and
use `run_on_your_data.py`.

## External dependencies

Four repositories are cloned beside this one for comparison data and are
**deliberately not committed** (each carries its own `.git`):

| Clone | Used by | Needed for |
|---|---|---|
| `TE_datasim` | `tende_datasets/external.py` | the paper's benchmark processes |
| `MMTT-Bench` | `experiments/mmtt-bench.py` | paired text + time-series data |
| `AGM-TE` | (reference) | the AGM-TE baseline |
| `minde` | (reference) | the predecessor method |

Install the optional extras you need:

```bash
uv sync --extra dev            # tests + matplotlib
uv sync --extra analysis       # forecasting arms, baselines (sklearn, pandas)
uv sync --extra text           # MMTT-Bench text encoders
```

`results/` is git-ignored, so a fresh clone starts empty and the notebooks
will not run until you regenerate the CSVs — see below.

## Reproducing the benchmark

```bash
uv sync --extra dev

# 1. produce the matrices (GPU; shards over whichever GPUs are free, resumable)
python experiments/run_benchmark.py --out results/bench

# 2. turn them into results (CPU, seconds)
python experiments/analyze.py --bench results/bench

# 3. figures and summaries
jupyter lab notebooks/results.ipynb
```

Every method produces the *same object* — the K×L matrix in both directions —
so they are compared on accuracy, on the structure they recover, and on cost:

| arm | how the matrix is built | cost at K=6, L=3 |
|---|---|---|
| `amortized` (ours) | **1 fit** per direction | ~12 min |
| `fixed` (published) | K·L fits per direction | ~3.5 h |
| `baselines` | K·L plug-in estimates | seconds to minutes |

Useful flags: `--arms amortized baselines` (skip the expensive ablation),
`--dry-run`, `--gpus 1 2`, `--seeds`, `--max-k/--max-l`.

## Datasets

```python
from tende_datasets import get_system, SYSTEMS, describe
print(describe())
src, tgt, gt, true_lags = get_system("lag_nonlin_m3", n=10_000, seed=0)
```

Eight systems, each with an **exact analytic TE(k, l)** so matrix estimates can
be scored cell by cell:

- `lag_linear_m3`, `lag_linear_two`, `lag_linear_m3_d4` — linear Gaussian with
  planted delays (one, two, and with redundant noise dimensions)
- `lag_nonlin_m3`, `lag_nonlin_m3_d4` — delayed threshold system; nonlinear, so
  linear estimators fail on it
- `flat_linear`, `flat_joint` — the TENDE paper's own systems via
  [te_datasim](https://github.com/dkornai/TE_datasim); Markov-1, and the (1,1)
  cell reproduces the published 0.1276 / 0.4152
- `neural_null` — te_datasim spiking simulator on a known-zero direction, i.e.
  a whole matrix of true zeros as a false-positive test

`tende_datasets` also holds the event/shock and drifting-delay generators used by the
localization experiments.

## What the matrix buys you

`tende.metrics` turns a TE(k, l) matrix into interpretable quantities, all
validated against analytic truth:

- **lag detection** — marginal gains ΔTE(k) = TE(k) − TE(k−1) pooled over `l`,
  thresholded relatively and absolutely so "no lag" is a possible answer
- **lag spectrum** — centroid (continuous-valued delay), spread, participation
  (effective number of contributing lags)
- **self-consistency diagnostics** — monotonicity in k, rank-1 structure,
  negativity: properties the true matrix must satisfy, so violations bound
  estimation error *without ground truth*
- **directional asymmetry** — TE_{x→y} − TE_{y→x} as a matrix; direction and
  the lag at which net flow appears
- **conditioning sensitivity** — ∂TE/∂l, a confound diagnostic: a steep decline
  means the apparent transfer is largely target autocorrelation
- **significance masks** — per-cell surrogate p-values

## Tests

```bash
python -m pytest tests/ -q     # 22 tests, ~9 min (GPU)
```
