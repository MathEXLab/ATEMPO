"""Adapter for the AGM-TE benchmark simulators (``te_datasim`` package).

The TENDE paper generates its synthetic benchmarks with the te_datasim
package of Kornai et al. (2025) (Appendix C.1, footnote "TE datasim",
https://github.com/dkornai/TE_datasim). The package's default parameters
reproduce the paper's ground truths exactly:

  linear Gaussian  (coupling 0.5, b_x 0.8, b_y 0.4, var_x = var_y = 0.2):
      TE(Y -> X) = 0.1276   (Table 1)
  joint process    (rho 0.9, lam 0.0):
      TE(X -> Y) = 0.4152   (Table 2)

Note the parameter conventions differ from tende.data: here the linear
Gaussian "lam" is the coupling strength, and the joint-process "lam" is the
threshold in Eq. (20) with rho fixed at 0.9.

Install the simulators with:
    uv pip install --python .venv/bin/python "git+https://github.com/dkornai/TE_datasim"
"""

from __future__ import annotations

import os
import sys

import numpy as np

_SIMULATORS = None


def _import_simulators():
    """Import te_datasim, working around its absolute intra-package imports
    (its modules do ``from baseclass import ...``, so the package directory
    itself must be on sys.path)."""
    global _SIMULATORS
    if _SIMULATORS is None:
        import te_datasim

        pkg_dir = os.path.dirname(te_datasim.__file__)
        if pkg_dir not in sys.path:
            sys.path.insert(0, pkg_dir)
        from te_datasim.jointprocess import (
            BVJointProcessSimulator,
            MVJointProcessSimulator,
        )
        from te_datasim.lineargaussian import (
            BVLinearGaussianSimulator,
            MVLinearGaussianSimulator,
        )

        _SIMULATORS = {
            ("linear_gaussian", "bv"): BVLinearGaussianSimulator,
            ("linear_gaussian", "mv"): MVLinearGaussianSimulator,
            ("joint", "bv"): BVJointProcessSimulator,
            ("joint", "mv"): MVJointProcessSimulator,
        }
    return _SIMULATORS


AGM_DEFAULT_LAM = {"linear_gaussian": 0.5, "joint": 0.0}


def agm_simulate(
    system: str,
    n: int,
    seed: int,
    lam: float | None = None,
    redundant: int = 0,
    replicates: int = 1,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Simulate one AGM-TE benchmark system and return (x, y, gt_xy, gt_yx).

    system: 'linear_gaussian' or 'joint'. lam: coupling (linear Gaussian) or
    threshold (joint); None uses the paper/package default. redundant: number
    of white-noise dimensions appended to both series (Eq. 21). replicates:
    number of independent process copies stacked side by side (Eq. 22).
    Ground truths come from the simulators' analytic_transfer_entropy.
    """
    if redundant and replicates > 1:
        raise ValueError("redundant and replicates are mutually exclusive")
    sims = _import_simulators()
    lam = AGM_DEFAULT_LAM[system] if lam is None else float(lam)

    if system == "linear_gaussian":
        params = dict(coupling=lam)
    else:
        params = dict(lam=lam)  # rho stays at the package default 0.9

    if redundant == 0 and replicates == 1:
        sim = sims[(system, "bv")](**params)
    else:
        sim = sims[(system, "mv")](
            **params,
            n_dim=replicates + redundant,  # total dims; informative = n_dim - n_redundant_dim
            n_redundant_dim=redundant,
        )
    x, y = sim.simulate(int(n), seed=int(seed))
    gt_xy = float(sim.analytic_transfer_entropy("X", "Y"))
    gt_yx = float(sim.analytic_transfer_entropy("Y", "X"))
    return x, y, gt_xy, gt_yx


def agm_ground_truth(system: str, lam: float | None = None) -> tuple[float, float]:
    """(TE_{X->Y}, TE_{Y->X}) for a te_datasim system at its default settings."""
    sims = _import_simulators()
    lam = AGM_DEFAULT_LAM[system] if lam is None else float(lam)
    params = dict(coupling=lam) if system == "linear_gaussian" else dict(lam=lam)
    sim = sims[(system, "bv")](**params)
    return (float(sim.analytic_transfer_entropy("X", "Y")),
            float(sim.analytic_transfer_entropy("Y", "X")))


def neural_null_pair(n: int, seed: int):
    """(src, tgt) from the spiking simulator on a known-zero direction:
    spike_counts -> neural_activity has TE exactly 0 at every lag."""
    import sys

    import te_datasim
    from pathlib import Path

    sys.path.insert(0, str(Path(te_datasim.__file__).parent))
    from te_datasim.neural import NeuralSimulator

    A = np.array([[-1.0, 0, 0], [0.5, -1, 0], [0, 0.5, -1.0]])
    C = np.array([[1.0], [0.0], [0.0]])
    sim = NeuralSimulator(A=A, C=C, samplerate=1)
    _, neural, _, spikes = sim.simulate(int(n), seed=int(seed))
    return np.asarray(spikes)[:, :1], np.asarray(neural)[: len(spikes), :1]
