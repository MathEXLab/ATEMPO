"""Benchmark data generation for the TENDE matrix estimator.

Every system exposes an exact analytic ground truth for TE(k, l), so matrix
estimates can be scored cell by cell rather than only at k = l = 1.

    from tempo_datasets import get_system, SYSTEMS, describe
    print(describe())
"""

from .classic import (
    joint_ground_truth,
    joint_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
    stack_linear,
    stack_redundant,
)
from .events import shock_ground_truth, shock_system
from .lagged import (
    delayed_threshold_ground_truth,
    delayed_threshold_system,
    drifting_delay_ground_truth,
    drifting_delay_system,
    lagged_linear_gaussian_ground_truth,
    lagged_linear_gaussian_system,
)
from .registry import (
    REGISTRY,
    SYSTEMS,
    System,
    describe,
    get_system,
    ground_truth_matrix,
    reverse_ground_truth_matrix,
)

__all__ = [
    "SYSTEMS", "REGISTRY", "System", "get_system", "describe",
    "ground_truth_matrix", "reverse_ground_truth_matrix",
    "linear_gaussian_system", "linear_gaussian_ground_truth",
    "joint_system", "joint_ground_truth", "stack_redundant", "stack_linear",
    "lagged_linear_gaussian_system", "lagged_linear_gaussian_ground_truth",
    "delayed_threshold_system", "delayed_threshold_ground_truth",
    "drifting_delay_system", "drifting_delay_ground_truth",
    "shock_system", "shock_ground_truth",
]
