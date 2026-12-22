"""A/B test sizing, simulated error rates, and the cost of peeking.

Sample sizes use the usual normal approximations. The simulations then check that the
formulas deliver what they promise: a 5% false positive rate when there is no effect, and
the planned power when the effect is exactly the minimum detectable effect (MDE).

Peeking means checking the result every day and stopping as soon as p < 0.05. Each look is
another chance for noise to cross the line, so the false positive rate climbs well above 5%.
O'Brien-Fleming boundaries fix this: very strict early on, close to 1.96 at the end.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def n_per_arm_proportion(p0: float, relative_mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Visitors per arm to detect a relative lift in a conversion rate (two-sided test)."""
    p1 = p0 * (1 + relative_mde)
    pbar = (p0 + p1) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / (p1 - p0) ** 2
    return math.ceil(n)


def n_per_arm_mean(sd: float, absolute_mde: float, alpha: float = 0.05, power: float = 0.8,
                   variance_reduction: float = 0.0) -> int:
    """Users per arm to detect a difference in means. variance_reduction is the share of
    variance removed by CUPED (rho squared), which cuts the sample in the same proportion."""
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return math.ceil(2 * (za + zb) ** 2 * sd ** 2 * (1 - variance_reduction) / absolute_mde ** 2)


def power_proportion(p0: float, p1: float, n: int, alpha: float = 0.05) -> float:
    pbar = (p0 + p1) / 2
    za = norm.ppf(1 - alpha / 2)
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n)
    se1 = math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
    d = abs(p1 - p0)
    return float(norm.cdf((d - za * se0) / se1) + norm.cdf((-d - za * se0) / se1))


def z_two_proportions(conv_a, n_a, conv_b, n_b):
    pa, pb = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    return (pb - pa) / se


def simulate_fixed(p0: float, p1: float, n: int, sims: int, rng: np.random.Generator) -> np.ndarray:
    """z statistics of `sims` independent experiments with n visitors per arm."""
    a = rng.binomial(n, p0, size=sims)
    b = rng.binomial(n, p1, size=sims)
    return z_two_proportions(a, n, b, n)


def simulate_daily_looks(p0: float, p1: float, n: int, looks: int, sims: int,
                         rng: np.random.Generator) -> np.ndarray:
    """z statistic after each day of an experiment whose n visitors per arm arrive evenly
    over `looks` days. Returns an array of shape (sims, looks)."""
    per_day = np.full(looks, n // looks)
    per_day[: n - per_day.sum()] += 1
    a = rng.binomial(per_day, p0, size=(sims, looks)).cumsum(axis=1)
    b = rng.binomial(per_day, p1, size=(sims, looks)).cumsum(axis=1)
    m = per_day.cumsum()
    return z_two_proportions(a, m, b, m)


def obrien_fleming(looks: int, alpha: float = 0.05, sims: int = 400_000, seed: int = 11) -> np.ndarray:
    """Two-sided O'Brien-Fleming boundaries for equally spaced looks.

    The boundary at look k is C / sqrt(k / K). C is set so that, with no effect, the chance of
    crossing any boundary is alpha; it is found by simulating the z statistic's path, which
    under the null is a scaled random walk.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, looks + 1) / looks
    steps = rng.standard_normal((sims, looks), dtype=np.float32)
    z = steps.cumsum(axis=1) / np.sqrt(np.arange(1, looks + 1, dtype=np.float32))
    c = np.quantile(np.max(np.abs(z) * np.sqrt(t).astype(np.float32), axis=1), 1 - alpha)
    return c / np.sqrt(t)


def first_crossing(z: np.ndarray, bounds) -> np.ndarray:
    """Index of the first look where |z| crosses its boundary, or -1 if it never does."""
    hit = np.abs(z) >= np.asarray(bounds)
    first = hit.argmax(axis=1)
    return np.where(hit.any(axis=1), first, -1)
