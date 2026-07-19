"""TENDE: Transfer Entropy Neural Diffusion Estimation.

Implementation of Galeano Munoz et al., "TENDE: Transfer Entropy Neural
Diffusion Estimation" (AISTATS 2026, arXiv:2510.14096).
"""

from .data import (
    build_te_windows,
    joint_ground_truth,
    joint_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
    stack_linear,
    stack_redundant,
)
# Original Implementation - Now not needed
# from .estimator import TENDE, transfer_entropy
# Added transfer_entropy_profile to enable variable (k, l)
from .estimator import TENDE, transfer_entropy, transfer_entropy_profile
from .lagged_data import (
    lagged_linear_gaussian_ground_truth,
    lagged_linear_gaussian_system,
)
from .network import ScoreNet
from .sde import VPSDE

__version__ = "0.1.0"

__all__ = [
    "TENDE",
    "transfer_entropy",
    "transfer_entropy_profile",  # Added to enable variable (k, l)
    "lagged_linear_gaussian_system",
    "lagged_linear_gaussian_ground_truth",
    "VPSDE",
    "ScoreNet",
    "build_te_windows",
    "linear_gaussian_system",
    "joint_system",
    "linear_gaussian_ground_truth",
    "joint_ground_truth",
    "stack_redundant",
    "stack_linear",
]
