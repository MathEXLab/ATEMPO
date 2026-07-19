import numpy as np
import pytest
import torch

from tende import (
    TENDE,
    VPSDE,
    build_te_windows,
    joint_ground_truth,
    joint_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
    transfer_entropy,
    transfer_entropy_profile,  # Added to enable variable (k, l)
)
from tende.estimator import build_lag_encoding  # Added to enable variable (k, l)


class TestVPSDE:
    def setup_method(self):
        self.sde = VPSDE()

    def test_variance_preserving_identity(self):
        t = torch.linspace(1e-5, 1.0, 100)
        assert torch.allclose(self.sde.k(t) ** 2 + self.sde.var(t), torch.ones_like(t), atol=1e-6)

    def test_importance_normalizer_matches_quadrature(self):
        t = torch.linspace(self.sde.t_min, 1.0, 2_000_001, dtype=torch.float64)
        integrand = self.sde.beta(t) / self.sde.var(t)
        z_quad = torch.trapezoid(integrand, t).item()
        assert abs(z_quad - self.sde.importance_normalizer) / z_quad < 1e-3

    def test_t_from_var_inverts(self):
        t = torch.linspace(0.01, 1.0, 50, dtype=torch.float64)
        assert torch.allclose(self.sde.t_from_var(self.sde.var(t)), t, atol=1e-8)

    def test_importance_samples_in_range(self):
        t = self.sde.sample_t_importance(10_000)
        assert t.min() >= self.sde.t_min and t.max() <= 1.0

    def test_chi_is_one_for_unit_sigma(self):
        # For sigma = 1 the VP-SDE keeps the N(0, I) reference invariant.
        t = torch.linspace(1e-5, 1.0, 100)
        assert torch.allclose(self.sde.chi(t, 1.0), torch.ones_like(t), atol=1e-6)


class TestWindows:
    def test_alignment(self):
        src = np.arange(10, dtype=float)
        tgt = np.arange(100, 110, dtype=float)
        Y, X, Z = build_te_windows(src, tgt, k=2, l=3)
        assert Y.shape == (7, 1) and X.shape == (7, 2) and Z.shape == (7, 3)
        # first sample is at t = max(k, l) = 3
        assert Y[0, 0] == tgt[3]
        np.testing.assert_array_equal(X[0], [src[2], src[1]])
        np.testing.assert_array_equal(Z[0], [tgt[2], tgt[1], tgt[0]])
        # last sample is at t = T - 1
        assert Y[-1, 0] == tgt[9]

    def test_multivariate(self):
        src = np.random.randn(50, 3)
        tgt = np.random.randn(50, 2)
        Y, X, Z = build_te_windows(src, tgt, k=2, l=2)
        assert Y.shape == (48, 2) and X.shape == (48, 6) and Z.shape == (48, 4)


class TestGroundTruth:
    def test_joint_matches_paper_value(self):
        # Table 2 reports 0.4152 for the joint system defaults (lam=0.5).
        te_xy, te_yx = joint_ground_truth(lam=0.5, rho=0.9655)
        assert te_yx == 0.0
        assert abs(te_xy - 0.4152) < 1e-3

    def test_linear_gaussian_zero_coupling(self):
        te_xy, te_yx = linear_gaussian_ground_truth(lam=0.0)
        assert te_xy == 0.0 and abs(te_yx) < 1e-12

    def test_linear_gaussian_positive_coupling(self):
        _, te_yx = linear_gaussian_ground_truth(bx=0.5, by=0.5, lam=0.5)
        # against a direct Monte Carlo of the analytic conditional variances
        assert te_yx > 0.0
        rng = np.random.default_rng(0)
        x, y = linear_gaussian_system(200_000, seed=1)
        cov = np.cov(np.stack([x[1:], x[:-1], y[:-1]]))
        v_full = cov[0, 0] - cov[0, 1:] @ np.linalg.solve(cov[1:, 1:], cov[1:, 0])
        v_x = cov[0, 0] - cov[0, 1] ** 2 / cov[1, 1]
        te_mc = 0.5 * np.log(v_x / v_full)
        assert abs(te_yx - te_mc) < 0.01


class TestEstimatorSmoke:
    """End-to-end checks on small problems (fast on GPU, slow-ish on CPU)."""

    def _run(self, approach, estimator, n=4000, epochs=250, seed=0):
        x, y = linear_gaussian_system(n, seed=seed)
        kwargs = dict(
            approach=approach, estimator=estimator, epochs=epochs,
            hidden=96, seed=seed,
        )
        te_yx = transfer_entropy(y, x, k=1, l=1, **kwargs)
        te_xy = transfer_entropy(x, y, k=1, l=1, **kwargs)
        return te_xy, te_yx

    @pytest.mark.parametrize("approach,estimator", [("conditional", 1), ("joint", 2)])
    def test_recovers_direction_linear_gaussian(self, approach, estimator):
        _, truth_yx = linear_gaussian_ground_truth()
        te_xy, te_yx = self._run(approach, estimator)
        # Null direction near zero, causal direction near ground truth.
        assert te_xy < 0.06
        assert abs(te_yx - truth_yx) < 0.06
        assert te_yx > 2 * te_xy

    def test_joint_system_direction(self):
        x, y = joint_system(4000, seed=0)
        truth_xy, _ = joint_ground_truth()
        kwargs = dict(approach="conditional", estimator=1, epochs=250, hidden=96, seed=0)
        te_xy = transfer_entropy(x, y, k=1, l=1, **kwargs)
        te_yx = transfer_entropy(y, x, k=1, l=1, **kwargs)
        assert te_yx < 0.08
        # finite-sample estimates sit somewhat below the 0.415 ground truth
        # (cf. Figure 1 of the paper at comparable T)
        assert abs(te_xy - truth_xy) < 0.18
        assert te_xy > 2 * te_yx


class TestLaggedSystem:
    """Known-lag synthetic system (tende.lagged_data) — analytic ground truths."""

    def test_lag1_reproduces_agm_benchmark_value(self):
        from tende import lagged_linear_gaussian_ground_truth as gt

        _, te = gt(1, 1, couplings={1: 0.5})
        assert abs(te - 0.1276) < 5e-4  # AGM-TE / paper Table 1

    def test_white_driver_step_profile(self):
        from tende import lagged_linear_gaussian_ground_truth as gt

        te = [gt(k, 1, couplings={3: 0.5}, by=0.0)[1] for k in range(1, 6)]
        assert te[0] == te[1] == 0.0        # no information before the true lag
        assert te[2] > 0.1                  # jump exactly at k = m = 3
        assert abs(te[3] - te[2]) < 1e-12   # flat afterwards

    def test_ar_driver_saturates_at_true_lag(self):
        from tende import lagged_linear_gaussian_ground_truth as gt

        te = [gt(k, 1, couplings={3: 0.5})[1] for k in range(1, 6)]
        assert te[0] < te[1] < te[2]        # gradual rise
        assert abs(te[4] - te[2]) < 1e-12   # saturated from k = m = 3

    def test_simulation_matches_analytic(self):
        import numpy as np

        from tende import (
            lagged_linear_gaussian_ground_truth as gt,
            lagged_linear_gaussian_system,
        )

        x, y = lagged_linear_gaussian_system(200_000, couplings={2: 0.5}, seed=0)
        rows = [x[3:], x[2:-1], y[2:-1], y[1:-2]]
        cov = np.cov(np.stack(rows))

        def cv(idx):
            c = np.array(idx)
            return cov[0, 0] - cov[0, c] @ np.linalg.solve(cov[np.ix_(c, c)], cov[c, 0])

        te_mc = 0.5 * np.log(cv([1]) / cv([1, 2, 3]))
        assert abs(te_mc - gt(2, 1, couplings={2: 0.5})[1]) < 0.01


# Added to incorporate tests of the lag-amortized estimator to enable variable (k, l)
class TestVariableLags:
    def test_lag_encoding_reduces_to_original_for_single_lags(self):
        assert build_lag_encoding(1, 1, 1, 1) == [1.0, 0.0, 0.0]     # ENC_COND_XZ
        assert build_lag_encoding(0, 1, 1, 1) == [1.0, -1.0, 0.0]    # ENC_COND_Z
        assert build_lag_encoding(0, 0, 1, 1) == [1.0, -1.0, -1.0]   # ENC_MARGINAL

    def test_lag_encoding_marks_deeper_lags_marginalized(self):
        assert build_lag_encoding(1, 2, 3, 2) == [1.0, 0.0, -1.0, -1.0, 0.0, 0.0]
        assert build_lag_encoding(3, 1, 3, 2) == [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]

    def test_estimate_rejects_lags_outside_trained_range(self):
        x, y = linear_gaussian_system(500, seed=0)
        Y, X, Z = build_te_windows(y, x, k=2, l=2)
        model = TENDE(epochs=1, seed=0).fit(Y, X, Z, k=2, l=2)
        with pytest.raises(ValueError):
            model.estimate(k=3, l=1)

    def test_profile_flat_for_markov_system(self):
        # The VAR(1) system is Markov of order 1, so the true TE surface is
        # constant: TE(k, l) = TE(1, 1) for all k, l >= 1. One amortized fit
        # must recover a flat surface at the ground truth level.
        x, y = linear_gaussian_system(4000, seed=0)
        _, truth = linear_gaussian_ground_truth()
        te = transfer_entropy_profile(y, x, max_k=2, max_l=2, epochs=350, seed=0)
        assert te.shape == (2, 2)
        assert np.all(np.abs(te - truth) < 0.09)
        te_null = transfer_entropy_profile(x, y, max_k=2, max_l=2, epochs=350, seed=0)
        assert np.all(np.abs(te_null) < 0.06)


class TestNetwork:
    def test_zero_init_output(self):
        model = TENDE(epochs=1)
        from tende.network import ScoreNet

        net = ScoreNet(1, 1, 1)
        y = torch.randn(8, 1)
        out = net(y, torch.randn(8, 1), torch.randn(8, 1), torch.rand(8), torch.zeros(8, 3))
        assert torch.allclose(out, torch.zeros_like(out))
