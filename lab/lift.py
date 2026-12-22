"""Retargeting: what last-click attribution claims versus what a holdout test measures.

Retargeting shows ads to people who already visited or left items in a basket. Many of them
were going to buy anyway, and the keenest are also the most likely to click an ad. Last-click
attribution credits every sale that follows an ad click to the ad, so it counts those
"would have bought anyway" sales as ad-driven.

A holdout test answers the real question. A random share of the audience is kept from seeing
the ads; the difference in conversion rates between the two groups is what the ads caused.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class Audience:
    treated: np.ndarray      # assigned to see ads (True) or held out (False)
    exposed: np.ndarray      # actually saw an ad (only possible if treated)
    clicked: np.ndarray      # clicked an ad before buying or not
    converted: np.ndarray    # bought within the window
    revenue: np.ndarray      # order value, zero if no purchase
    true_incremental: float  # expected extra conversions caused by the ads
    spend: float             # media cost of the campaign (Rs)


def simulate_audience(n: int, holdout: float, rng: np.random.Generator, base_rate: float = 0.06,
                      lift_pp: float = 0.003, exposure: float = 0.85, cpm: float = 120.0,
                      impressions_per_user: float = 20.0, aov: float = 1400.0) -> Audience:
    """A 14-day retargeting campaign aimed at recent site visitors and basket abandoners.

    Buying intent varies a lot (beta distributed around base_rate). Ads raise the chance of
    buying by lift_pp percentage points for anyone who sees them. People with high intent
    click more, which is what fools last-click attribution.
    """
    treated = rng.random(n) >= holdout
    intent = rng.beta(0.8, 0.8 / base_rate - 0.8, size=n)                 # mean = base_rate
    exposed = treated & (rng.random(n) < exposure)
    p_buy = np.clip(intent + np.where(exposed, lift_pp, 0.0), 0, 1)
    converted = rng.random(n) < p_buy
    p_click = np.where(exposed, 0.015 + 1.6 * intent, 0.0)
    clicked = rng.random(n) < np.clip(p_click, 0, 1)
    revenue = np.where(converted, rng.gamma(4.0, aov / 4.0, size=n), 0.0)
    spend = exposed.sum() * impressions_per_user * cpm / 1000
    return Audience(treated, exposed, clicked, converted, revenue,
                    true_incremental=float(exposed.sum() * lift_pp), spend=float(spend))


def last_click(a: Audience) -> dict:
    """What an ad platform's last-click report would show: every purchase after a click."""
    credited = a.converted & a.clicked
    revenue = float(a.revenue[credited].sum())
    return {"conversions": int(credited.sum()), "revenue": revenue, "roas": revenue / a.spend}


def holdout_estimate(a: Audience, level: float = 0.90) -> dict:
    """Incremental conversions and revenue from the randomised holdout, with intervals.

    The effect per assigned person is scaled up to the whole treated group. Revenue uses the
    difference in revenue per person, so it also captures changes in order value.
    """
    t, c = a.treated, ~a.treated
    z = norm.ppf(0.5 + level / 2)
    nt = t.sum()
    diff_rate = a.converted[t].mean() - a.converted[c].mean()
    se_rate = np.sqrt(a.converted[t].var(ddof=1) / nt + a.converted[c].var(ddof=1) / c.sum())
    diff_rev = a.revenue[t].mean() - a.revenue[c].mean()
    se_rev = np.sqrt(a.revenue[t].var(ddof=1) / nt + a.revenue[c].var(ddof=1) / c.sum())
    inc_rev = diff_rev * nt
    return {
        "incremental_conversions": float(diff_rate * nt),
        "conversions_interval": [float((diff_rate - z * se_rate) * nt), float((diff_rate + z * se_rate) * nt)],
        "incremental_revenue": float(inc_rev),
        "iroas": float(inc_rev / a.spend),
        "iroas_interval": [float((diff_rev - z * se_rev) * nt / a.spend), float((diff_rev + z * se_rev) * nt / a.spend)],
        "relative_lift": float(diff_rate / a.converted[c].mean()),
    }
