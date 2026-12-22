"""Weekly orders for 28 Indian states, with free shipping switched on in some of them.

Three versions of the same world:
  clean      10 states switch on in week 27; the effect is a constant 5%; trends are parallel
  trending   the same, but the switched-on states were already growing faster
  staggered  three cohorts switch on in weeks 14, 27 and 40; the effect starts at 2% and grows
             by 0.5 points a week to a 10% ceiling; 10 states never switch on
Effects are in log points, so 0.05 is roughly a 5% rise in orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .did import NEVER

STATES = ["Uttar Pradesh", "Maharashtra", "Bihar", "West Bengal", "Madhya Pradesh", "Tamil Nadu",
          "Rajasthan", "Karnataka", "Gujarat", "Andhra Pradesh", "Odisha", "Telangana", "Kerala",
          "Jharkhand", "Assam", "Punjab", "Chhattisgarh", "Haryana", "Uttarakhand", "Himachal Pradesh",
          "Tripura", "Meghalaya", "Manipur", "Nagaland", "Goa", "Arunachal Pradesh", "Mizoram", "Sikkim"]
WEEKS = 52


def effect_path(rel_week: np.ndarray, kind: str) -> np.ndarray:
    if kind == "staggered":
        return np.where(rel_week >= 0, np.minimum(0.02 + 0.005 * rel_week, 0.10), 0.0)
    return np.where(rel_week >= 0, 0.05, 0.0)


def simulate(kind: str = "clean", seed: int = 7) -> tuple[pd.DataFrame, float]:
    """Returns the panel and the true average effect on treated state-weeks after launch."""
    rng = np.random.default_rng(seed)
    n = len(STATES)
    order = rng.permutation(n)
    cohort = np.full(n, NEVER)
    if kind == "staggered":
        cohort[order[:6]], cohort[order[6:12]], cohort[order[12:18]] = 14, 27, 40
    else:
        cohort[order[:10]] = 27
    level = rng.normal(np.log(4000), 0.6, n)
    week = np.arange(WEEKS)
    season = 0.08 * np.sin(2 * np.pi * (week - 10) / 52) + 0.12 * np.exp(-((week - 42) / 2.5) ** 2)
    common = season + 0.004 * week + rng.normal(0, 0.015, WEEKS)
    slope = rng.normal(0, 0.0008, n)
    if kind == "trending":
        slope = slope + np.where(cohort < NEVER, 0.0025, 0.0)
    noise = np.zeros((WEEKS, n))
    shocks = rng.normal(0, 0.03, (WEEKS, n))
    for t in range(1, WEEKS):
        noise[t] = 0.4 * noise[t - 1] + shocks[t]
    rel = week[:, None] - cohort[None, :]
    effect = effect_path(rel, kind) * (cohort[None, :] < NEVER)
    y = level[None, :] + common[:, None] + slope[None, :] * week[:, None] + noise + effect
    df = pd.DataFrame({
        "state": np.repeat(np.array(STATES)[None, :], WEEKS, axis=0).ravel(),
        "week": np.repeat(week, n),
        "cohort": np.tile(cohort, WEEKS),
        "log_orders": y.ravel(),
        "true_effect": effect.ravel(),
    })
    treated_post = (df["cohort"] < NEVER) & (df["week"] >= df["cohort"])
    return df, float(df.loc[treated_post, "true_effect"].mean())
