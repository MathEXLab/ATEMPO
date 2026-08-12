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
| `notebooks/` | `results.ipynb` — summaries and figures, reads the CSVs only |
| `tests/` | unit + end-to-end tests |

Inside `tende/`: `estimator` (the `TENDE` class and entry points), `network`
(amortized score network), `sde` (variance-preserving SDE), `metrics` (matrix
characterizations), `baselines` (competing estimators), `viz` (plot
primitives).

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
