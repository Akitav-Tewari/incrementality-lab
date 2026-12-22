"""Daily sales for 40 Indian cities, and a regional campaign with a known effect.

Each city's log sales combine its own size and growth rate with three shared patterns that
cities feel to different degrees: the national festive season (Diwali falls in the pre-period),
a metro pattern of month-start and sale-event peaks, and the monsoon, which lifts the south
and softens the north. Day-of-week effects and autocorrelated noise sit on top.

Tier-2 cities grow faster than the metros, and the campaign cities were picked because they
were growing faster than others of their kind. That is realistic, since brands test where they
expect growth, and it is one of the things that trips up simple before-and-after comparisons.
The other is timing: the weeks just before launch include Diwali.

growth_boost sets how much faster the campaign cities grow. At the default, some untreated
cities still grow as fast, so a blend of them can keep pace. Set it high and no blend can,
which is the stress test for synthetic control.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CITIES = {
    # name: (population in millions, metro?, south?)
    "Delhi": (29.0, 1, 0), "Mumbai": (20.7, 1, 0), "Kolkata": (15.1, 1, 0), "Bengaluru": (12.8, 1, 1),
    "Chennai": (11.2, 1, 1), "Hyderabad": (10.3, 1, 1), "Ahmedabad": (8.4, 1, 0), "Surat": (7.2, 1, 0),
    "Pune": (6.8, 1, 0), "Jaipur": (4.1, 0, 0), "Lucknow": (3.8, 0, 0), "Kanpur": (3.2, 0, 0),
    "Indore": (3.2, 0, 0), "Nagpur": (3.0, 0, 0), "Kochi": (2.9, 0, 1), "Coimbatore": (2.8, 0, 1),
    "Bhopal": (2.5, 0, 0), "Patna": (2.4, 0, 0), "Visakhapatnam": (2.3, 0, 1), "Vadodara": (2.2, 0, 0),
    "Agra": (2.0, 0, 0), "Ludhiana": (1.9, 0, 0), "Nashik": (1.9, 0, 0), "Madurai": (1.8, 0, 1),
    "Rajkot": (1.8, 0, 0), "Varanasi": (1.7, 0, 0), "Srinagar": (1.6, 0, 0), "Aurangabad": (1.6, 0, 0),
    "Amritsar": (1.4, 0, 0), "Ranchi": (1.4, 0, 0), "Chandigarh": (1.3, 0, 0), "Guwahati": (1.3, 0, 0),
    "Mysuru": (1.2, 0, 1), "Thiruvananthapuram": (1.7, 0, 1), "Vijayawada": (1.6, 0, 1),
    "Bhubaneswar": (1.2, 0, 0), "Dehradun": (1.0, 0, 0), "Mangaluru": (0.9, 0, 1), "Jodhpur": (1.4, 0, 0),
    "Raipur": (1.3, 0, 0),
}
TREATED = ["Pune", "Hyderabad", "Ahmedabad", "Jaipur", "Lucknow"]
START = pd.Timestamp("2025-04-21")
PRE_DAYS = 196                      # 21 Apr to 2 Nov 2025, Diwali on 20 Oct inside it
DIWALI = pd.Timestamp("2025-10-20")


@dataclass
class GeoPanel:
    sales: pd.DataFrame             # days x cities, Rs per day
    treated: list
    pre: np.ndarray
    post: np.ndarray
    true_lift: float
    true_incremental: float         # Rs over the test window
    spend: float                    # campaign cost, Rs


def _factors(days: pd.DatetimeIndex) -> np.ndarray:
    t = np.arange(len(days))
    d = (days - DIWALI).days.values
    festive = 0.30 * np.exp(-((d + 10) / 9.0) ** 2) - 0.10 * np.exp(-((d - 12) / 8.0) ** 2) \
        + 0.06 * np.sin(2 * np.pi * t / 365.0)
    dom = days.day.values
    sale_events = np.isin(days.strftime("%m-%d"), ["07-12", "07-13", "07-14", "09-26", "09-27", "12-05", "12-06"])
    metro = 0.05 * (dom <= 5) + 0.18 * sale_events
    doy = days.day_of_year.values
    monsoon = 0.08 * np.exp(-((doy - 200) / 35.0) ** 2)
    return np.vstack([festive, metro, monsoon])


def simulate(seed: int = 2026, test_days: int = 28, lift: float = 0.06, spend: float = 4e5,
             growth_boost: float = 0.04) -> GeoPanel:
    rng = np.random.default_rng(seed)
    names = list(CITIES)
    days = pd.date_range(START, periods=PRE_DAYS + test_days, freq="D")
    f = _factors(days)
    t_years = np.arange(len(days)) / 365.0
    pop = np.array([CITIES[c][0] for c in names])
    metro = np.array([CITIES[c][1] for c in names])
    south = np.array([CITIES[c][2] for c in names])
    is_treated = np.isin(names, TREATED)

    base = 5.0e3 * pop ** 1.1 * np.where(metro == 1, 1.5, 1.0)            # Rs per day
    growth = np.where(metro == 1, 0.15, 0.20) + rng.normal(0, 0.06, len(names)) + growth_boost * is_treated
    load = np.vstack([rng.normal(1.0, 0.15, len(names)),
                      np.where(metro == 1, 1.0, 0.35) + rng.normal(0, 0.1, len(names)),
                      np.where(south == 1, 1.0, -0.6) + rng.normal(0, 0.15, len(names))])
    weekly = np.array([0.97, 0.96, 0.97, 0.98, 1.02, 1.06, 1.04])
    eps = np.zeros((len(days), len(names)))
    shocks = rng.normal(0, 0.045, size=eps.shape) * (1 + 0.6 / np.sqrt(pop))
    for i in range(1, len(days)):
        eps[i] = 0.35 * eps[i - 1] + shocks[i]
    log_sales = np.log(base) + np.outer(t_years, growth) + f.T @ load + eps
    sales = np.exp(log_sales) * weekly[days.dayofweek.values][:, None]

    pre = np.arange(len(days)) < PRE_DAYS
    post = ~pre
    baseline = sales[:, is_treated][post].sum()
    sales[np.ix_(post, is_treated)] *= 1 + lift
    df = pd.DataFrame(sales, index=days, columns=names)
    return GeoPanel(df, TREATED, pre, post, lift, float(baseline * lift), spend)


def naive_estimates(panel: GeoPanel) -> dict:
    """Before-and-after, and difference-in-differences against all other cities."""
    s = panel.sales
    tr = s[panel.treated].sum(axis=1).values
    ctrl = s.drop(columns=panel.treated).sum(axis=1).values
    window = panel.post.sum()
    before = tr[panel.pre][-window:].mean()               # same number of days just before launch
    after = tr[panel.post].mean()
    pre_post = after / before - 1
    did = (after / before) / (ctrl[panel.post].mean() / ctrl[panel.pre][-window:].mean()) - 1
    return {"before_after": float(pre_post), "diff_in_diff": float(did)}
