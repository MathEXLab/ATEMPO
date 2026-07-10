# TENDE: Transfer Entropy Neural Diffusion Estimation

Implementation of [Galeano Muñoz et al., *TENDE: Transfer Entropy Neural
Diffusion Estimation* (AISTATS 2026, arXiv:2510.14096)](https://arxiv.org/abs/2510.14096).

TENDE estimates transfer entropy — the directed information flow between two
time series, `TE_{X→Y}(k, ℓ) = I(Y_t; X_{t-1:t-k} | Y_{t-1:t-ℓ})` — using
score-based diffusion models. A single amortized denoising score network
learns the conditional/marginal score functions of the future target, and the
conditional mutual information is recovered from the score-difference
representation of the KL divergence (Franzese et al., 2023).

## Install

```bash
uv sync --extra dev
```

## Usage

```python
from tende import transfer_entropy, linear_gaussian_system

x, y = linear_gaussian_system(10_000, seed=0)   # y drives x, not vice versa

te_yx = transfer_entropy(y, x, k=1, l=1)   # > 0
te_xy = transfer_entropy(x, y, k=1, l=1)   # ≈ 0
```

Variable-lag amortization (the lag amortization suggested in the paper's
conclusion): one training run at maximum lags returns the whole TE lag
surface, since using fewer lags is a marginalization the per-lag encoding
already expresses. Additions for this are marked in the source with
`# Added ... to enable variable (k, l)`; superseded lines are kept under
`# Original Implementation - Now not needed`.

```python
from tende import transfer_entropy_profile

te = transfer_entropy_profile(x, y, max_k=5, max_l=2)   # (5, 2) array,
te[3, 1]                                                 # = TE(k=4, l=2)
```

Lower-level API:

```python
from tende import TENDE, build_te_windows

Y, X, Z = build_te_windows(source, target, k=2, l=2)
model = TENDE(approach="conditional", estimator=1, epochs=250)
model.fit(Y, X, Z, k=2, l=2)          # k, l give the lag structure of X, Z
te = model.estimate(mc_iters=10)      # TE(2, 2) in nats
te_11 = model.estimate(k=1, l=1)      # any smaller lag pair, same model
```

## The four variants

| Variant  | `approach`    | `estimator` | Paper eq. |
|----------|---------------|-------------|-----------|
| TENDE-c  | `conditional` | `1`         | Eq. (15) — expected KL between conditional scores (non-negative by construction; generally preferred) |
| TENDEσ-c | `conditional` | `2`         | Eq. (16) — difference of conditional entropies via a Gaussian reference |
| TENDE-j  | `joint`       | `1`         | Eq. (17) — difference of mutual informations |
| TENDEσ-j | `joint`       | `2`         | Eq. (18) — MI difference via a Gaussian reference |

The `conditional` approach amortizes two score functions
(`p(Y|X,Z)`, `p(Y|Z)`) into one network; `joint` additionally learns the
marginal score `p(Y)`.

## Implementation notes (Appendix D of the paper)

- **VP-SDE** with linear schedule `β(t) = 0.1 + 19.9 t`, `t ∈ [0, 1]`; the
  Gaussian transition kernel is used so no SDE integration is ever needed.
- **Score network**: U-Net-style MLP with residual blocks, skip connections,
  GroupNorm, sinusoidal time embedding passed through a two-layer GELU MLP and
  injected via scale-shift; zero-initialized output layer. The role of each
  input is signalled by an encoding vector `[e1,e2,e3] ∈ {-1,0,1}³`
  (1 = variable whose score is learned, 0 = conditioning, −1 = marginalized/zeroed).
- **Training** (Algorithm 2): denoising score matching with a randomly sampled
  encoding per sample, Adam + EMA (0.999), z-score preprocessing.
- **Importance sampling** of the diffusion time, `q(t) ∝ g_t²/var(t)`
  (closed-form CDF for the VP schedule), at both training and estimation time.
- `σ = 1` for the Gaussian-reference variants; under the VP-SDE this makes the
  reference invariant (`χ_t ≡ 1`).

## Relation to the MINDE reference code

The paper states its implementation was adapted from
[MINDE](https://github.com/MustaphaBounoua/minde) (Franzese et al., 2023);
a clone lives in `minde/` for reference. This implementation was
cross-checked against it:

- The importance-sampled KL/entropy estimator formulas in
  `minde/src/libs/info_measures.py` match `TENDE.estimate` exactly
  (same `Z_is · ½ E‖Δε̂‖²` form, same `χ_t = k_t²σ² + var(t)` Gaussian
  reference), and the training step (diffuse only the scored variable, keep
  conditioning inputs clean, zero marginalized ones) matches `TENDE.fit`.
- Defaults adopted from MINDE: `lr = 1e-2`, hidden width heuristic
  (total input dim ≤ 10 → 64, ≤ 50 → 128, else 256), batch 256, 250+ epochs,
  EMA 0.999, `σ = 1`, importance sampling at training and estimation.
- One deliberate difference: MINDE signals each variable's role through a
  per-variable time input (`t` = scored, `0` = conditioning, `1` =
  marginalized), whereas the TENDE paper specifies an explicit encoding
  vector `[e1, e2, e3] ∈ {-1, 0, 1}³` appended to the network input — this
  implementation follows the paper.

MINDE's modules are not imported directly: they are structured around
two-variable MI with a PyTorch-Lightning training loop, while TE needs the
(Y, X, Z) triplet structure, so the relevant pieces were reimplemented in
plain PyTorch.

## Reproduce the synthetic benchmark

```bash
uv run python examples/benchmark.py           # T = 10000, both systems, 4 variants
uv run python examples/benchmark.py --quick   # fast smoke run
```

Ground truths: for the VAR(1) linear Gaussian system (Eq. 19) the exact TE is
computed from the stationary Lyapunov covariance; for the threshold-coupled
joint system (Eq. 20), `TE_{X→Y} = -½(1-Φ(λ)) log(1-ρ²)` (Zhang et al., 2019).

## Tests

```bash
uv run pytest
```
