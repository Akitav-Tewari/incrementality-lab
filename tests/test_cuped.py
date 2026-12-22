import numpy as np
import pytest

from lab import cuped as C


def test_theta_is_covariance_over_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    y = 2.5 * x + rng.normal(size=1000)
    assert C.theta(y, x) == pytest.approx(np.cov(x, y)[0, 1] / np.var(x, ddof=1))


def test_adjustment_keeps_the_mean_and_cuts_variance_by_rho_squared():
    rng = np.random.default_rng(1)
    y, x, _ = C.simulate_users(100_000, 0.0, rng)
    adj = C.adjust(y, x)
    rho = np.corrcoef(x, y)[0, 1]
    assert adj.mean() == pytest.approx(y.mean())
    assert adj.var() / y.var() == pytest.approx(1 - rho ** 2, rel=1e-6)


def test_simulated_customers_have_realistic_correlation():
    y, x, _ = C.simulate_users(100_000, 0.0, np.random.default_rng(2))
    assert 0.45 < np.corrcoef(x, y)[0, 1] < 0.65


def test_cuped_and_naive_agree_on_average_and_cuped_is_tighter():
    rng = np.random.default_rng(3)
    naive, cuped = [], []
    for _ in range(60):
        y, x, t = C.simulate_users(20_000, 0.035, rng)
        naive.append(C.diff_in_means(y, t)[0])
        cuped.append(C.cuped_effect(y, x, t)[0])
    true = 0.035 * 14 * 780 * np.exp(0.35 ** 2 / 2) * np.exp(0.25 ** 2 / 2) * 0.035
    assert np.mean(cuped) == pytest.approx(true, abs=2.0)
    assert np.std(cuped) < 0.9 * np.std(naive)
