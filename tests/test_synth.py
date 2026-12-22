import numpy as np
import pytest

from lab import geo as G
from lab import synth as S


def test_weights_are_non_negative_and_sum_to_one():
    rng = np.random.default_rng(0)
    donors = rng.lognormal(size=(100, 8))
    w = S.fit_weights(donors, rng.lognormal(size=100))
    assert np.all(w >= 0) and w.sum() == pytest.approx(1)


def test_exact_blend_is_recovered():
    rng = np.random.default_rng(1)
    donors = np.exp(rng.normal(0, 0.2, size=(120, 6)).cumsum(axis=0) * 0.1) * 100
    true_w = np.array([0.5, 0.3, 0.2, 0, 0, 0])
    target = donors @ true_w
    pre = np.arange(120) < 90
    fit = S.synth(target, donors, pre, ~pre)
    assert fit.lift == pytest.approx(0, abs=1e-3)
    assert fit.pre_fit_error < 1e-3


def test_placebo_inference():
    placebos = np.random.default_rng(2).normal(0, 0.01, 999)
    inf = S.placebo_inference(0.06, placebos)
    assert inf["p_value"] == pytest.approx(1 / 1000)
    assert inf["interval"][0] < 0.06 < inf["interval"][1]


def test_geo_panel_and_its_known_effect():
    p = G.simulate(seed=7, lift=0.06)
    assert p.sales.shape == (G.PRE_DAYS + 28, 40)
    assert p.post.sum() == 28
    base = G.simulate(seed=7, lift=0.0)
    extra = (p.sales[p.treated] - base.sales[p.treated]).values[p.post].sum()
    assert extra == pytest.approx(p.true_incremental, rel=1e-9)


def test_before_and_after_is_fooled_by_diwali_but_synthetic_control_is_close():
    p = G.simulate(seed=7, lift=0.06)
    t = p.sales[p.treated].sum(axis=1).values
    fit = S.synth(t, p.sales.drop(columns=p.treated).values, p.pre, p.post)
    assert G.naive_estimates(p)["before_after"] < 0
    assert fit.lift == pytest.approx(0.06, abs=0.02)
