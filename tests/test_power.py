import numpy as np
import pytest

from lab import power as P


def test_sample_size_matches_the_textbook_formula():
    # 3% baseline, 10% relative lift, 5% two-sided, 80% power
    assert P.n_per_arm_proportion(0.03, 0.10) == 53_211


def test_power_at_the_planned_sample_size_is_80_percent():
    n = P.n_per_arm_proportion(0.05, 0.08)
    assert P.power_proportion(0.05, 0.05 * 1.08, n) == pytest.approx(0.80, abs=0.002)


def test_cuped_variance_reduction_cuts_sample_in_proportion():
    full = P.n_per_arm_mean(sd=900, absolute_mde=15)
    reduced = P.n_per_arm_mean(sd=900, absolute_mde=15, variance_reduction=0.31)
    assert reduced / full == pytest.approx(0.69, abs=0.001)


def test_simulated_false_positive_rate_and_power():
    rng = np.random.default_rng(0)
    n = P.n_per_arm_proportion(0.03, 0.10)
    z0 = P.simulate_fixed(0.03, 0.03, n, 20_000, rng)
    z1 = P.simulate_fixed(0.03, 0.033, n, 20_000, rng)
    assert (np.abs(z0) >= 1.96).mean() == pytest.approx(0.05, abs=0.006)
    assert (np.abs(z1) >= 1.96).mean() == pytest.approx(0.80, abs=0.015)


def test_obrien_fleming_boundaries_are_strict_early_and_keep_alpha():
    b = P.obrien_fleming(28, sims=100_000)
    assert np.all(np.diff(b) < 0)
    assert b[0] > 10 and 2.0 < b[-1] < 2.3
    rng = np.random.default_rng(1)
    looks = P.simulate_daily_looks(0.03, 0.03, 50_000, 28, 20_000, rng)
    assert (P.first_crossing(looks, b) >= 0).mean() == pytest.approx(0.05, abs=0.007)
    assert (P.first_crossing(looks, np.full(28, 1.96)) >= 0).mean() > 0.2


def test_first_crossing():
    z = np.array([[0.5, 2.5, 3.0], [0.1, 0.2, 0.3]])
    assert P.first_crossing(z, [2.0, 2.0, 2.0]).tolist() == [1, -1]
