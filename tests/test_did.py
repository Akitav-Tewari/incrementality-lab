import numpy as np
import pandas as pd
import pytest

from lab import did as D
from lab import states as ST


def test_twfe_matches_statsmodels():
    smf = pytest.importorskip("statsmodels.formula.api")
    df, _ = ST.simulate("clean")
    df["D"] = (df["week"] >= df["cohort"]).astype(float)
    m = smf.ols("log_orders ~ D + C(state) + C(week)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["state"])[0]})
    mine = D.twfe(df)
    assert mine["estimate"] == pytest.approx(m.params["D"], rel=1e-8)
    assert mine["se"] == pytest.approx(m.bse["D"], rel=1e-6)


def test_callaway_santanna_with_one_cohort_is_the_two_by_two_comparison():
    df, _ = ST.simulate("clean")
    wide = df.pivot_table(index="week", columns="state", values="log_orders")
    cohort = df.groupby("state")["cohort"].first()
    tr = wide.loc[:, cohort[cohort < D.NEVER].index].mean(axis=1)
    ctrl = wide.loc[:, cohort[cohort == D.NEVER].index].mean(axis=1)
    gap = tr - ctrl
    manual = (gap.loc[27:] - gap.loc[26]).mean()
    assert D.callaway_santanna(df)["overall"] == pytest.approx(manual)


def test_event_study_recovers_the_clean_effect():
    df, true = ST.simulate("clean", seed=3)
    es = D.event_study(df)
    assert es["estimate"].loc[0:].mean() == pytest.approx(true, abs=0.025)


def test_one_wild_bootstrap_draw_equals_a_direct_refit():
    df, _ = ST.simulate("clean")
    rel = (df["week"] - df["cohort"]).where(df["cohort"] < D.NEVER).clip(-8, 12)
    ks = [k for k in range(-8, 13) if k != -1]
    x, _ = D._design(df, pd.DataFrame({f"k{k}": (rel == k).astype(float) for k in ks}))
    y, g = df["log_orders"].values, df["state"].values
    xi, rank = np.linalg.pinv(x.T @ x), np.linalg.matrix_rank(x)
    pre = [i for i, k in enumerate(ks) if k < -1]
    keep = [i for i in range(x.shape[1]) if i not in pre]
    fitted = x[:, keep] @ np.linalg.lstsq(x[:, keep], y, rcond=None)[0]
    _, inv = np.unique(g, return_inverse=True)
    flips = np.random.default_rng(5).choice([-1.0, 1.0], size=(len(set(g)), 1))[inv, 0]
    b, v = D.ols_cluster(fitted + flips * (y - fitted), x, g)
    direct = D._wald(b, v, pre)
    # with one draw the p-value is 1 if that draw's statistic is at least the observed one, else 1/2
    assert D._wild_bootstrap_p(x, y, g, xi, rank, pre, direct - 1e-6, 1, np.random.default_rng(5)) == 1.0
    assert D._wild_bootstrap_p(x, y, g, xi, rank, pre, direct + 1e-6, 1, np.random.default_rng(5)) == 0.5


def test_pretrend_test_flags_a_strong_pre_trend():
    df, _ = ST.simulate("trending", seed=2)
    df.loc[df["cohort"] < D.NEVER, "log_orders"] += 0.01 * df["week"]
    assert D.event_study(df, boot=199, rng=np.random.default_rng(0))["pretrend_p"] < 0.05


def test_staggered_twfe_is_pulled_down_but_callaway_santanna_is_not():
    tw, cs, truth = [], [], []
    for s in range(20):
        df, true = ST.simulate("staggered", seed=100 + s)
        tw.append(D.twfe(df)["estimate"])
        cs.append(D.callaway_santanna(df)["overall"])
        truth.append(true)
    assert np.mean(tw) < np.mean(truth) - 0.01
    assert np.mean(cs) == pytest.approx(np.mean(truth), abs=0.01)


def test_bootstrap_standard_error_is_sensible():
    df, _ = ST.simulate("staggered")
    se = D.cs_bootstrap(df, 99, np.random.default_rng(0))
    assert 0.003 < se["overall_se"] < 0.05
