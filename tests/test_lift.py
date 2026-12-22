import numpy as np

from lab import lift as L


def test_holdout_recovers_the_true_return_and_last_click_overstates_it():
    rng = np.random.default_rng(0)
    a = L.simulate_audience(800_000, 0.15, rng)
    truth = a.true_incremental * 1400 / a.spend
    h = L.holdout_estimate(a)
    assert h["iroas_interval"][0] < truth < h["iroas_interval"][1]
    assert L.last_click(a)["roas"] > 3 * truth


def test_interval_coverage_is_close_to_90_percent():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(60):
        a = L.simulate_audience(200_000, 0.2, rng)
        lo, hi = L.holdout_estimate(a)["iroas_interval"]
        hits += lo <= a.true_incremental * 1400 / a.spend <= hi
    assert 0.78 <= hits / 60 <= 0.98


def test_last_click_only_credits_converters_who_clicked():
    rng = np.random.default_rng(2)
    a = L.simulate_audience(50_000, 0.15, rng)
    credited = L.last_click(a)["conversions"]
    assert credited == int((a.converted & a.clicked & a.treated).sum())
