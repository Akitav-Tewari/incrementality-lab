"""CUPED: using each customer's pre-experiment behaviour to make a test more precise.

Revenue per user is noisy mainly because customers differ: some always spend a lot. Spend
before the test predicts spend during it. CUPED subtracts the predictable part:

    y_adjusted = y - theta * (x - mean(x)),   theta = cov(x, y) / var(x)

where x is pre-period spend. Randomisation makes x independent of the treatment, so the
adjustment cannot bias the effect; it only removes noise. The variance falls by a share
equal to rho squared, the squared correlation between x and y, and the sample a test needs
falls in the same proportion.
"""
from __future__ import annotations

import numpy as np


def theta(y: np.ndarray, x: np.ndarray) -> float:
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def adjust(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return y - theta(y, x) * (x - x.mean())


def diff_in_means(y: np.ndarray, treated: np.ndarray) -> tuple[float, float]:
    """Difference in means and its standard error (unequal variances)."""
    a, b = y[~treated], y[treated]
    est = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    return float(est), float(se)


def cuped_effect(y: np.ndarray, x: np.ndarray, treated: np.ndarray) -> tuple[float, float]:
    """Treatment effect on CUPED-adjusted outcomes. theta is estimated on both groups pooled."""
    return diff_in_means(adjust(y, x), treated)


def simulate_users(n_per_arm: int, effect: float, rng: np.random.Generator,
                   pre_days: int = 56, test_days: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spend per customer before and during a test, for a skincare brand's repeat buyers.

    Each customer has a buying rate (gamma distributed, so a few customers buy often) and a
    typical basket size. Pre-period and test-period spend share both, which is what makes
    them correlated. Treated customers buy `effect` (relative) more often during the test.
    """
    n = 2 * n_per_arm
    treated = np.zeros(n, dtype=bool)
    treated[rng.permutation(n)[:n_per_arm]] = True
    rate = rng.gamma(shape=0.6, scale=1 / 0.6, size=n) * 0.035            # purchases per day
    basket = rng.lognormal(mean=np.log(780), sigma=0.35, size=n)            # Rs per order
    pre_orders = rng.poisson(rate * pre_days)
    test_orders = rng.poisson(rate * test_days * np.where(treated, 1 + effect, 1.0))
    noise = lambda k: np.where(k > 0, rng.lognormal(0, 0.25, size=n), 0.0)  # basket varies by order
    x = pre_orders * basket * noise(pre_orders)
    y = test_orders * basket * noise(test_orders)
    return y, x, treated
