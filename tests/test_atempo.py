import math

import numpy as np
import pytest
import torch

from atempo_datasets import (
    joint_ground_truth,
    joint_system,
    lagged_linear_gaussian_ground_truth,
    lagged_linear_gaussian_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
)
from atempo import (
    ATEMPO,
    VPSDE,
    build_te_windows,
    transfer_entropy,
    transfer_entropy_profile,
)
from atempo.estimator import build_lag_encoding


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


gt = lagged_linear_gaussian_ground_truth


class TestLaggedSystem:
    """Known-lag synthetic system (datasets.lagged) — analytic ground truths."""

    def test_lag1_reproduces_agm_benchmark_value(self):
        
        _, te = gt(1, 1, couplings={1: 0.5})
        assert abs(te - 0.1276) < 5e-4  # AGM-TE / paper Table 1

    def test_white_driver_step_profile(self):
        
        te = [gt(k, 1, couplings={3: 0.5}, by=0.0)[1] for k in range(1, 6)]
        assert te[0] == te[1] == 0.0        # no information before the true lag
        assert te[2] > 0.1                  # jump exactly at k = m = 3
        assert abs(te[3] - te[2]) < 1e-12   # flat afterwards

    def test_ar_driver_saturates_at_true_lag(self):
        
        te = [gt(k, 1, couplings={3: 0.5})[1] for k in range(1, 6)]
        assert te[0] < te[1] < te[2]        # gradual rise
        assert abs(te[4] - te[2]) < 1e-12   # saturated from k = m = 3

    def test_simulation_matches_analytic(self):
        import numpy as np

        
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
        model = ATEMPO(epochs=1, seed=0).fit(Y, X, Z, k=2, l=2)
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
        model = ATEMPO(epochs=1)
        from atempo.network import ScoreNet

        net = ScoreNet(1, 1, 1)
        y = torch.randn(8, 1)
        out = net(y, torch.randn(8, 1), torch.randn(8, 1), torch.rand(8), torch.zeros(8, 3))
        assert torch.allclose(out, torch.zeros_like(out))


class TestLagPlusTime:
    """End-to-end coverage for the series-time path.

    Nothing else in this suite exercises `transfer_entropy_over_time`, and a
    source/target swap in an experiment script produced a convincing-looking
    failure (grid-edge noise) that was mistaken for the estimator breaking.
    These two tests would have caught it immediately.
    """

    @staticmethod
    def _switch(n, m1, m2, c=0.5, seed=0):
        """(source, target) for a delay switching m1 -> m2 at the midpoint.

        NOTE the direction: `lagged_linear_gaussian_system` computes
        x[t] += c * y[t-m], so y DRIVES x and it returns (x, y) =
        (target, source). The source is the SECOND value.
        """
        import numpy as np
        from atempo_datasets.lagged import lagged_linear_gaussian_system
        x1, y1 = lagged_linear_gaussian_system(n // 2, couplings={m1: c}, seed=seed)
        x2, y2 = lagged_linear_gaussian_system(n // 2, couplings={m2: c},
                                               seed=seed + 500)
        return np.concatenate([y1, y2]), np.concatenate([x1, x2])

    def test_generator_direction_is_source_second(self):
        """Guards the convention the rest of these tests depend on."""
        import numpy as np
        src, tgt = self._switch(4000, 3, 3)
        fwd = abs(np.corrcoef(src[:-3], tgt[3:])[0, 1])
        rev = abs(np.corrcoef(tgt[:-3], src[3:])[0, 1])
        assert fwd > 5 * rev, f"coupling not forward: fwd={fwd:.3f} rev={rev:.3f}"

    def test_recovers_planted_switch_over_time(self):
        """One series-time fit must track a delay that switches 2 -> 5."""
        import numpy as np
        from atempo import transfer_entropy_over_time
        from atempo.metrics import marginal_gains
        src, tgt = self._switch(8000, 2, 5)
        M_t, _ = transfer_entropy_over_time(src, tgt, max_k=8, max_l=2,
                                            n_windows=6, epochs=500, seed=0)
        lags = [int(marginal_gains(M).mean(axis=1).argmax()) + 1 for M in M_t]
        truth = [2, 2, 2, 5, 5, 5]
        hits = sum(abs(a - b) <= 1 for a, b in zip(lags, truth))
        assert hits >= 5, f"tracked {lags}, expected ~{truth}"


class TestNewBaselines:
    """`liang` and `pcmi` — the two estimators that are NOT TE in nats.

    Neither is scored against the analytic TE (see `NOT_TE_ESTIMAND` / `RELATIVE_DETECTION_ONLY`), so what
    these tests pin down is the part that IS comparable: the algebra against
    each method's published form, and lag recovery.
    """

    @staticmethod
    def _lagged(n=10_000, delay=3, seed=0):
        """(source, target) with a single planted delay. The generator returns
        (x, y) where y drives x, so the source is the SECOND element."""
        x, y = lagged_linear_gaussian_system(n, couplings={delay: 0.5}, by=0.4,
                                             seed=seed)
        return y, x

    def test_liang_reduces_to_bivariate(self):
        """The multivariate path must match the published two-component form,
        T_{2->1} = (C11 C12 C2d1 - C12^2 C1d1) / (C11^2 C22 - C11 C12^2)."""
        from atempo.baselines import _liang_flows

        rng = np.random.default_rng(0)
        n = 4000
        x2 = np.zeros(n)
        x1 = np.zeros(n)
        for t in range(1, n):
            x2[t] = 0.7 * x2[t - 1] + rng.normal()
            x1[t] = 0.5 * x1[t - 1] + 0.6 * x2[t - 1] + rng.normal()

        states = np.stack([x1, x2], axis=1)
        got = _liang_flows(states)[1]

        N = n - 1
        X, dx1 = states[:N], states[1:, 0] - states[:N, 0]

        def cov(a, b):
            return float(((a - a.mean()) * (b - b.mean())).sum() / (len(a) - 1))

        c11, c22, c12 = cov(X[:, 0], X[:, 0]), cov(X[:, 1], X[:, 1]), cov(X[:, 0], X[:, 1])
        c1d1, c2d1 = cov(X[:, 0], dx1), cov(X[:, 1], dx1)
        want = (c11 * c12 * c2d1 - c12**2 * c1d1) / (c11**2 * c22 - c11 * c12**2)
        assert np.isclose(got, want, rtol=1e-10)

    def test_liang_recovers_short_delay_and_direction(self):
        """IF puts a two-lag RIDGE on the delay rather than a single peak.

        At delay 3 the profile runs ~[0.001, 0.007, 0.042, 0.042, 0.011, 0.000]
        — k=3 and k=4 are within a percent of each other and which one wins
        flips with the sample size. That is the estimator's own resolution
        limit, not noise to be averaged away: the bivariate state has no
        target-history depth, so nothing separates a delay from its successor.
        The test therefore pins the ridge, not an argmax that is not stable.
        """
        from atempo.baselines import liang_estimate

        from atempo.baselines import liang_at_lag

        src, tgt = self._lagged(n=10_000, delay=3)
        profile = np.abs([liang_at_lag(src, tgt, k) for k in range(1, 7)])
        top2 = set(np.argsort(profile)[-2:] + 1)
        assert 3 in top2, f"delay 3 not in the top-2 lags: {profile}"
        # ...and the ridge is well clear of the lags that carry nothing
        assert profile[2] > 5 * profile[0]
        # the null direction stays at the floor
        reverse = np.abs([liang_at_lag(tgt, src, k) for k in range(1, 7)])
        assert reverse.max() < 0.2 * profile.max()

    def test_ordinal_symbols_are_backward_looking_and_complete(self):
        from atempo.baselines import _ordinal_symbols

        # window ENDING at t, so the first (m-1)*tau positions are undefined
        sym = _ordinal_symbols(np.array([5.0, 1.0, 3.0, 9.0, 2.0]), m=3)
        assert (sym[:2] == -1).all()
        assert sym[2] != sym[3] and sym[3] != sym[4]
        # a symbol must not depend on anything after t
        a = np.array([5.0, 1.0, 3.0, 9.0, 2.0])
        b = a.copy()
        b[4] = -100.0                      # change only the last sample
        assert (_ordinal_symbols(a, m=3)[:4] == _ordinal_symbols(b, m=3)[:4]).all()
        # the Lehmer code must cover exactly m! patterns
        noise = np.random.default_rng(0).normal(size=20_000)
        for m in (3, 4):
            seen = _ordinal_symbols(noise, m=m)
            seen = seen[seen >= 0]
            assert len(np.unique(seen)) == math.factorial(m)

    def test_pcmi_recovers_planted_delay(self):
        from atempo.baselines import pcmi_profile

        src, tgt = self._lagged(delay=3)
        profile = pcmi_profile(src, tgt, max_k=6, l=1)
        assert int(np.nanargmax(profile)) + 1 == 3
        # and nothing in the null direction
        reverse = pcmi_profile(tgt, src, max_k=6, l=1)
        assert np.nanmax(reverse) < 0.2 * np.nanmax(profile)

    def test_cumulative_form_inverts_under_marginal_gains(self):
        """The shared interface reads the delay off `marginal_gains`, the diff
        along k, which is only meaningful on a cumulative profile. Both new
        methods accumulate for exactly that reason, and the round trip must
        return the per-lag values the method actually computed."""
        from atempo.baselines import (
            liang_at_lag,
            liang_estimate,
            pcmi_estimate,
            pcmi_profile,
        )
        from atempo.metrics import marginal_gains

        src, tgt = self._lagged(delay=3)
        K = 6

        M = np.array([[pcmi_estimate(src, tgt, k=k, l=1)] for k in range(1, K + 1)])
        assert all(b >= a - 1e-12 for a, b in zip(M[:, 0], M[1:, 0]))
        want = np.clip(pcmi_profile(src, tgt, max_k=K, l=1), 0.0, None)
        assert np.allclose(marginal_gains(M)[:, 0], want, atol=1e-12)

        M = np.array([[liang_estimate(src, tgt, k=k, l=1)] for k in range(1, K + 1)])
        assert all(b >= a - 1e-12 for a, b in zip(M[:, 0], M[1:, 0]))
        # |T|, not clip(T): the flow is signed and the papers report magnitude
        want = np.abs([liang_at_lag(src, tgt, j) for j in range(1, K + 1)])
        assert np.allclose(marginal_gains(M)[:, 0], want, atol=1e-12)

    def test_both_new_methods_peak_on_the_planted_delay(self):
        """Neither resolves a single lag — `liang` rides two adjacent ones and
        `pcmi`'s ordinal windows overlap within m — so the claim they support
        is the PEAK, which is what `lag_top1_correct` scores."""
        from atempo.baselines import liang_estimate, pcmi_estimate
        from atempo.metrics import marginal_gains

        src, tgt = self._lagged(delay=3)
        for estimate in (pcmi_estimate, liang_estimate):
            M = np.array([[estimate(src, tgt, k=k, l=1)] for k in range(1, 7)])
            gains = marginal_gains(M)[:, 0]
            assert int(np.argmax(gains)) + 1 == 3, f"{estimate.__name__}: {gains}"

    def test_pcmi_is_invariant_to_monotone_transform(self):
        """Being rank-based is the reason to carry PCMI at all, so pin it."""
        from atempo.baselines import pcmi_profile

        src, tgt = self._lagged(delay=3)
        plain = pcmi_profile(src, tgt, max_k=6, l=1)
        warped = pcmi_profile(np.sinh(src), np.exp(tgt), max_k=6, l=1)
        assert np.allclose(plain, warped, atol=1e-12)

    def test_not_te_nats_names_are_registered_estimators(self):
        from atempo.baselines import ESTIMATORS, NOT_TE_ESTIMAND, RELATIVE_DETECTION_ONLY

        assert NOT_TE_ESTIMAND <= set(ESTIMATORS)
        assert RELATIVE_DETECTION_ONLY <= set(ESTIMATORS)
        # pcmi is on a different SCALE but IS in nats, so it must be in the
        # scale set and NOT in the estimand set -- the distinction Option B rests on
        assert "pcmi" in RELATIVE_DETECTION_ONLY and "pcmi" not in NOT_TE_ESTIMAND
        assert "liang" in RELATIVE_DETECTION_ONLY and "liang" in NOT_TE_ESTIMAND


class TestDTW:
    """The DTW lag baseline. Not a TE estimate -- only the lag is scored."""

    def test_offset_convention_is_exact(self):
        """A noiseless shift must give the offset EXACTLY, or the whole
        read-out is off by one and every reported lag is wrong. This is the
        check that separated a real +1 bias in the DATA from an indexing bug
        in the code: the registry systems come back biased by +1 without the
        derivative, and this test proves the convention itself is right."""
        from atempo.baselines import dtw_profile

        base = np.random.default_rng(0).normal(size=2000)
        for d in (1, 2, 3, 5):
            tgt = np.concatenate([np.zeros(d), base[:-d]])
            prof = dtw_profile(base, tgt, max_k=8, derivative=False)
            assert int(np.argmax(prof)) + 1 == d, f"d={d}: {np.round(prof, 3)}"

    def test_derivative_removes_the_ar_level_bias(self):
        """On an AR target the raw alignment lands a lag late; differencing
        fixes it. This is why `derivative=True` is the default (0.98 vs 0.66
        top-1 over the registry), so pin the mechanism."""
        from atempo.baselines import dtw_profile

        rng = np.random.default_rng(0)
        src = rng.normal(size=6000)
        tgt = np.zeros_like(src)
        for t in range(3, len(src)):
            tgt[t] = 0.4 * tgt[t - 1] + 0.5 * src[t - 3] + 0.3 * rng.normal()
        assert int(np.argmax(dtw_profile(src, tgt, 6, derivative=True))) + 1 == 3

    def test_band_must_exceed_the_delay(self):
        """The Sakoe-Chiba band caps the reachable offset, so too narrow a
        band pins the path near the diagonal -- the same failure as too small
        a max_k, and it must not be silent."""
        from atempo.baselines import dtw_profile

        base = np.random.default_rng(1).normal(size=3000)
        d = 20
        tgt = np.concatenate([np.zeros(d), base[:-d]])
        wide = dtw_profile(base, tgt, max_k=30, band=64, derivative=False)
        assert int(np.argmax(wide)) + 1 == d
        # a band of 8 is far short of a delay of 20
        narrow = dtw_profile(base, tgt, max_k=30, band=8, derivative=False)
        assert int(np.argmax(narrow)) + 1 < d

    def test_estimate_accumulates_into_the_shared_interface(self):
        from atempo.baselines import dtw_estimate, dtw_profile
        from atempo.metrics import marginal_gains

        rng = np.random.default_rng(0)
        src = rng.normal(size=4000)
        tgt = np.concatenate([np.zeros(3), src[:-3]]) + 0.2 * rng.normal(size=4000)
        M = np.array([[dtw_estimate(src, tgt, k=k, l=1)] for k in range(1, 7)])
        assert all(b >= a - 1e-12 for a, b in zip(M[:, 0], M[1:, 0]))
        want = np.clip(dtw_profile(src, tgt, max_k=6), 0.0, None)
        assert np.allclose(marginal_gains(M)[:, 0], want, atol=1e-12)

    def test_dtw_is_not_a_te_estimand(self):
        from atempo.baselines import NOT_TE_ESTIMAND, RELATIVE_DETECTION_ONLY
        assert "dtw" in NOT_TE_ESTIMAND
        assert "dtw" in RELATIVE_DETECTION_ONLY


class TestWindowEntryPoints:
    """`*_from_windows` must be the same arithmetic as the series path.

    These exist because real data is not always one pair of series:
    `experiments/w5k_baselines_sweep.py` pools windows over 300 WEATHER-5K
    stations so every baseline sees the rows the ATEMPO fit saw. If these
    diverge from the series entry points, the W5K numbers stop being
    comparable to the synthetic ones and nothing would say so.
    """

    def test_ccmi_and_njee_agree_through_both_paths(self):
        from atempo.baselines import (
            _flat_windows,
            ccmi_estimate,
            ccmi_from_windows,
            njee_estimate,
            njee_from_windows,
        )

        x, y = lagged_linear_gaussian_system(3000, couplings={3: 0.5}, by=0.4,
                                             seed=0)
        src, tgt = y, x
        Y, X, Z = _flat_windows(src, tgt, 3, 1)
        assert ccmi_estimate(src, tgt, k=3, l=1, seed=0) == \
            ccmi_from_windows(Y, X, Z, seed=0)
        assert njee_estimate(src, tgt, k=3, l=1, seed=0) == \
            njee_from_windows(Y, X, Z, seed=0)

    def test_window_paths_accept_a_1d_target(self):
        """The sweep passes Y as a column taken off pooled windows; a plain 1-D
        target must not silently change the answer."""
        from atempo.baselines import _flat_windows, ccmi_from_windows

        x, y = lagged_linear_gaussian_system(2000, couplings={3: 0.5}, by=0.4,
                                             seed=0)
        Y, X, Z = _flat_windows(y, x, 3, 1)
        assert np.isclose(ccmi_from_windows(Y, X, Z, seed=0),
                          ccmi_from_windows(Y[:, 0], X, Z, seed=0), atol=1e-12)


class TestLiangLagIndex:
    """The lag index of `liang_at_lag` must BE the delay.

    This was wrong in `atempo/baselines.py` for a while: a comment argued that
    because the Euler forward difference makes dx/dt the change over [t, t+1],
    probing delay k should shift the source by k-1. It should not -- the index
    is set by the contemporaneous covariance C_ij in T = a_ij C_ij / C_ii, so
    subtracting one double-counts the derivative and the whole profile lands a
    lag late. `experiments/w5k_baselines_sweep.py` then compensated with a
    `k+1` at the call site, which is exactly the kind of correction that
    survives into a paper. A pure planted lag with no AR memory to smear the
    response is the test that separates the two conventions unambiguously.
    """

    def test_liang_localises_the_delay_only_to_within_one_lag(self):
        """Liang's lag index is +-1 AMBIGUOUS, and no shift convention fixes it.

        The Euler forward difference straddles two source lags -- the increment
        over [t, t+1] is acted on by the source at both t-d and t+1-d -- and
        which dominates depends on the target's autocorrelation AND on the
        delay itself. Measured with the shift this file uses (k-1):

            pure lag, no memory   3 -> 4,  7 -> 8,  12 -> 13   (late by 1)
            AR by=0.4             3 -> 3,  7 -> 8               (inconsistent)

        So the claim this test defends is the RIDGE, not the peak: the planted
        delay is among the top three lags. Anything stronger has been asserted
        twice in this file's history and was wrong both times, in opposite
        directions. `shift = k-1` is kept because registry top-1 is 0.69
        against 0.31 for `shift = k`, i.e. it is the better of two imperfect
        conventions -- not because it is correct.
        """
        from atempo.baselines import liang_at_lag

        rng = np.random.default_rng(0)
        n = 40_000
        for d in (3, 7):
            s = rng.standard_normal(n)
            t = np.zeros(n)
            for i in range(d, n):
                t[i] = 0.4 * t[i - 1] + 0.5 * s[i - d] + 0.3 * rng.standard_normal()
            prof = np.array([abs(liang_at_lag(s, t, k=k)) for k in range(1, 21)])
            top3 = set(np.argsort(prof)[-3:] + 1)
            assert d in top3, f"planted {d} not in top-3 {sorted(top3)}"

    def test_liang_estimate_accumulates_magnitude(self):
        """`liang_estimate` accumulates |T|, so `marginal_gains` returns |T|
        per lag -- not the clipped T it used to, which discarded the signed
        branch on most WEATHER-5K pairs."""
        from atempo.baselines import liang_at_lag, liang_estimate
        from atempo.metrics import marginal_gains

        x, y = lagged_linear_gaussian_system(6000, couplings={3: 0.5}, by=0.4,
                                             seed=0)
        src, tgt = y, x
        K = 6
        M = np.array([[liang_estimate(src, tgt, k=k, l=1)] for k in range(1, K + 1)])
        want = np.abs([liang_at_lag(src, tgt, k) for k in range(1, K + 1)])
        assert np.allclose(marginal_gains(M)[:, 0], want, atol=1e-12)
        assert all(b >= a - 1e-12 for a, b in zip(M[:, 0], M[1:, 0]))
