"""The single place that defines every benchmark system and its ground truth.

Each system is described by a spec giving

    simulate(n, seed) -> (src, tgt)   with TE_{src -> tgt} the causal direction
    gt(k, l)          -> float        exact TE at those query lags
    reverse_gt(k, l)  -> float|None   exact TE of the reverse direction, or
                                      None where it is not known analytically
    true_lags         -> list[int]    the planted coupling delays ([] if none)

so experiments never hard-code a system and every consumer (benchmarks,
analysis, notebooks) sees identical data and identical ground truth.

    from tempo_datasets import get_system, SYSTEMS
    src, tgt, gt, true_lags = get_system("lag_nonlin_m3", n=10_000, seed=0)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Callable

import numpy as np

from .classic import stack_redundant
from .lagged import (
    delayed_threshold_ground_truth,
    delayed_threshold_system,
    multi_source_ground_truth,
    multi_source_system,
    lagged_linear_gaussian_ground_truth,
    lagged_linear_gaussian_system,
)

# AGM/te_datasim linear-VAR parameters, so its exact TE(k, l) can be computed
AGM_LINEAR = dict(couplings={1: 0.5}, bx=0.8, by=0.4, sx=sqrt(0.2), sy=sqrt(0.2))


@dataclass
class System:
    name: str
    description: str
    family: str            # linear | nonlinear | external
    true_lags: list[int]
    simulate: Callable     # (n, seed) -> (src, tgt), causal direction src -> tgt
    gt: Callable           # (k, l) -> float
    reverse_gt: Callable | None   # (k, l) -> float, or None if unknown
    redundant_dims: int = 0
    causal_source_col: int | None = None   # which source column is causal,
                                           # when only one of several is


def _with_noise_dims(sim, d):
    """Wrap a simulator so d independent white-noise dimensions are stacked
    onto both series — leaves the transfer entropy unchanged."""
    def wrapped(n, seed):
        src, tgt = sim(n, seed)
        return (stack_redundant(src, d, seed=10_000 + seed),
                stack_redundant(tgt, d, seed=20_000 + seed))
    return wrapped


def _lagged_linear(couplings, by=0.4):
    def sim(n, seed):
        x, y = lagged_linear_gaussian_system(n, couplings=couplings, by=by, seed=seed)
        return y, x            # y drives x
    gt = lambda k, l: lagged_linear_gaussian_ground_truth(
        k, l, couplings=couplings, by=by)[1]
    return sim, gt


def _lagged_nonlinear(m=3):
    def sim(n, seed):
        x, y = delayed_threshold_system(n, m=m, seed=seed)
        return x, y            # x drives y
    gt = lambda k, l: delayed_threshold_ground_truth(k, l, m=m)[0]
    return sim, gt


def _external(kind):
    """te_datasim systems used by the TENDE paper. Markov-1, so flat in k;
    the linear one is NOT flat in l (deeper target history explains away
    ~0.002 nats), which the analytic Lyapunov form captures exactly."""
    def sim(n, seed):
        from .external import agm_simulate
        x, y, gxy, gyx = agm_simulate(
            "linear_gaussian" if kind == "linear" else "joint", n, seed=seed)
        return (y, x) if kind == "linear" else (x, y)
    if kind == "linear":
        gt = lambda k, l: lagged_linear_gaussian_ground_truth(k, l, **AGM_LINEAR)[1]
    else:
        from .external import agm_ground_truth
        gt = lambda k, l: agm_ground_truth("joint")[0]
    return sim, gt


def _neural_null():
    """te_datasim spiking simulator, on the pair whose TE is known to be
    exactly zero at every lag (spike_counts -> neural_activity). The reverse
    direction is genuinely causal with no closed form."""
    def sim(n, seed):
        from .external import neural_null_pair
        return neural_null_pair(n, seed)
    return sim, (lambda k, l: 0.0)


def _build() -> dict[str, System]:
    out: dict[str, System] = {}

    def add(name, description, family, true_lags, sim, gt, reverse_gt, d=0,
            causal_col=None):
        out[name] = System(name, description, family, true_lags,
                           _with_noise_dims(sim, d) if d else sim,
                           gt, reverse_gt, d, causal_col)

    zero = lambda k, l: 0.0

    sim, gt = _lagged_linear({3: 0.5})
    add("lag_linear_m3", "lagged linear Gaussian, delay 3", "linear", [3], sim, gt, zero)
    add("lag_linear_m3_d4", "lagged linear Gaussian, delay 3, +4 noise dims",
        "linear", [3], sim, gt, zero, d=4)

    sim2, gt2 = _lagged_linear({2: 0.4, 4: 0.4})
    add("lag_linear_two", "lagged linear Gaussian, delays 2 and 4", "linear",
        [2, 4], sim2, gt2, zero)

    # harder variants: the effect is spread over several delays rather than
    # sitting at one, and/or the coupling is weak enough that the whole
    # downstream benefit is only a few percent
    simd, gtd = _lagged_linear({2: 0.2, 3: 0.3, 4: 0.2})
    add("lag_linear_spread", "lagged linear Gaussian, delay spread over 2-4",
        "linear", [2, 3, 4], simd, gtd, zero)

    simw, gtw = _lagged_linear({3: 0.15})
    add("lag_linear_weak", "lagged linear Gaussian, delay 3, weak coupling",
        "linear", [3], simw, gtw, zero)

    # long-delay systems for the matched-window forecasting test: with the
    # causal lag at 20, a lookback window of width W < 20 starting at k=1
    # cannot contain it, so window POSITION can be compared at equal width
    # (and therefore equal model capacity). b_y is the driver's AR
    # coefficient and controls how much a non-containing window still learns
    # by proxy: b_y=0 is a white driver, where TE(k) is exactly 0 for k < 20.
    siml, gtl = _lagged_linear({20: 0.5}, by=0.0)
    add("lag_linear_m20", "lagged linear Gaussian, delay 20, white driver",
        "linear", [20], siml, gtl, zero)

    simla, gtla = _lagged_linear({20: 0.5}, by=0.4)
    add("lag_linear_m20_ar", "lagged linear Gaussian, delay 20, AR(1) driver",
        "linear", [20], simla, gtla, zero)

    sim3, gt3 = _lagged_nonlinear(3)
    add("lag_nonlin_m3", "delayed threshold (nonlinear), delay 3", "nonlinear",
        [3], sim3, gt3, zero)
    add("lag_nonlin_m3_d4", "delayed threshold (nonlinear), delay 3, +4 noise dims",
        "nonlinear", [3], sim3, gt3, zero, d=4)

    sim4, gt4 = _external("linear")
    add("flat_linear", "te_datasim linear-VAR (TENDE paper)", "external",
        [1], sim4, gt4, zero)
    sim5, gt5 = _external("joint")
    add("flat_joint", "te_datasim joint process (TENDE paper)", "external",
        [1], sim5, gt5, zero)

    # five AR candidate sources, only source 0 causal (at delay 3): feature
    # selection is 1-of-(5 x K) rather than 1-of-K
    add("lag_multisource",
        "5 AR candidate sources, only source 0 causal at delay 3", "linear",
        [3],
        lambda n, seed: multi_source_system(n, m=3, n_sources=5, seed=seed),
        lambda k, l: multi_source_ground_truth(k, l, m=3)[0],
        zero, causal_col=0)

    # bidirectional feedback: the ONLY systems here whose reverse-direction TE
    # is non-zero. Every other entry has reverse_gt = 0, which makes a
    # direction test near-vacuous; these span strongly x->y, through exactly
    # symmetric, to strongly y->x, so direction becomes a graded question with
    # an exact answer in both directions.
    from .lagged import bidirectional_ground_truth, bidirectional_system

    for tag, a, b in (("strong", 0.50, 0.10), ("mixed", 0.40, 0.20),
                      ("symmetric", 0.30, 0.30), ("reversed", 0.15, 0.45)):
        cxy, cyx = {2: a}, {4: b}
        add(f"lag_bidir_{tag}",
            f"bidirectional: x->y @2 (c={a}), y->x @4 (c={b})", "linear", [2],
            (lambda cx, cy: lambda n, seed: bidirectional_system(
                n, c_xy=cx, c_yx=cy, seed=seed))(cxy, cyx),
            (lambda cx, cy: lambda k, l: bidirectional_ground_truth(
                k, l, c_xy=cx, c_yx=cy)[0])(cxy, cyx),
            (lambda cx, cy: lambda k, l: bidirectional_ground_truth(
                k, l, c_xy=cx, c_yx=cy)[1])(cxy, cyx))

    # mean-blind couplings: Cov(y_t, x_{t-20}) = 0 exactly, so an OLS
    # regression on all candidate lags cannot find the delay (it returns
    # 26/26/21 and 12/22/28 respectively). Every other system in this registry
    # plants its delay in the conditional mean and is therefore recoverable by
    # linear regression, which is why these two are the ones that actually
    # discriminate a TE estimator. See SUMMARY §5.2.
    from .meanblind import (
        squared_coupling_ground_truth, squared_coupling_system,
        volatility_coupling_ground_truth, volatility_coupling_system)

    add("lag_sq_m20", "squared coupling at delay 20 (mean-blind)", "nonlinear",
        [20],
        lambda n, seed: squared_coupling_system(n, seed=seed),
        squared_coupling_ground_truth, zero)

    add("lag_vol_m20", "volatility spillover at delay 20 (mean-blind)",
        "nonlinear", [20],
        lambda n, seed: volatility_coupling_system(n, seed=seed),
        volatility_coupling_ground_truth, zero)

    sim6, gt6 = _neural_null()
    add("neural_null", "te_datasim spiking, known-zero direction", "external",
        [], sim6, gt6, None)
    return out


REGISTRY = _build()
SYSTEMS = list(REGISTRY)


def get_system(name: str, n: int = 10_000, seed: int = 0):
    """(src, tgt, gt_fn, true_lags) for one system; TE_{src->tgt} is causal."""
    if name not in REGISTRY:
        raise ValueError(f"unknown system {name!r}; have {SYSTEMS}")
    s = REGISTRY[name]
    src, tgt = s.simulate(n, seed)
    return src, tgt, s.gt, list(s.true_lags)


def ground_truth_matrix(name: str, max_k: int, max_l: int) -> np.ndarray:
    """Analytic TE(k, l) matrix — cheap, no simulation."""
    gt = REGISTRY[name].gt
    return np.array([[gt(k, l) for l in range(1, max_l + 1)]
                     for k in range(1, max_k + 1)])


def reverse_ground_truth_matrix(name: str, max_k: int, max_l: int) -> np.ndarray | None:
    """Analytic TE(k, l) of the REVERSE direction, or None where unknown."""
    rev = REGISTRY[name].reverse_gt
    if rev is None:
        return None
    return np.array([[rev(k, l) for l in range(1, max_l + 1)]
                     for k in range(1, max_k + 1)])


def describe() -> str:
    lines = [f"{'system':22s}{'family':11s}{'lags':>8s}  description"]
    for s in REGISTRY.values():
        lines.append(f"{s.name:22s}{s.family:11s}{str(s.true_lags):>8s}  {s.description}")
    return "\n".join(lines)
