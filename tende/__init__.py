"""TENDE — score-based transfer entropy estimation over a matrix of lags.

This package is the estimator: training a diffusion model that answers
TE(k, l) for a whole grid of source/conditioning lags from a single fit, and
evaluating the resulting matrix.

    from tende import transfer_entropy_profile
    M = transfer_entropy_profile(src, tgt, max_k=6, max_l=3)   # (6, 3) matrix

Layout
    estimator   TENDE (fit / estimate / local_estimate), and the two
                convenience entry points below
    network     the amortized denoising score network
    sde         variance-preserving SDE and its importance sampling
    metrics     characterizations of a TE(k, l) matrix (lag detection, lag
                spectrum, self-consistency diagnostics, directional
                asymmetry, conditioning sensitivity, significance masks)
    baselines   competing estimators behind the same interface
    viz         plotting primitives for matrices and comparisons

Benchmark data generation lives in the separate `datasets` package.

Implementation of Galeano Munoz et al., "TENDE: Transfer Entropy Neural
Diffusion Estimation" (AISTATS 2026, arXiv:2510.14096), extended with lag
amortization.
"""

from .data import build_te_windows
from .estimator import TENDE, transfer_entropy, transfer_entropy_profile
from .network import ScoreNet
from .sde import VPSDE

__version__ = "0.2.0"

__all__ = [
    "TENDE",
    "transfer_entropy",
    "transfer_entropy_profile",
    "build_te_windows",
    "ScoreNet",
    "VPSDE",
]
