"""Experiment planner: size a test, see what peeking costs, and compare ways of measuring lift.

The planning tabs compute live. The geo and staggered-rollout tabs show the saved results of
run_lab.py from outputs/, so the page loads quickly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from lab import lift as L  # noqa: E402
from lab import power as P  # noqa: E402

st.set_page_config(page_title="Incrementality lab", layout="wide")
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9aa0a6", "#1f2328"


def stat(col, label, value, note):
    """A metric with a short note under it."""
    col.metric(label, value)
    col.caption(note)


@st.cache_data
def results():
    return json.loads((OUT / "results.json").read_text(encoding="utf-8"))


@st.cache_data
def table(name):
    return pd.read_csv(OUT / name)


@st.cache_data
def boundaries(looks: int) -> np.ndarray:
    return P.obrien_fleming(looks, sims=200_000)


@st.cache_data
def peeking(p0: float, n: int, looks: int, sims: int = 4000) -> dict:
    rng = np.random.default_rng(looks)
    z = P.simulate_daily_looks(p0, p0, n, looks, sims, rng)
    first_naive = P.first_crossing(z, np.full(looks, 1.96))
    first_obf = P.first_crossing(z, boundaries(looks))
    day = np.arange(1, looks + 1)
    return {
        "curve": pd.DataFrame({
            "Look": np.r_[day, day],
            "Share wrongly called a winner": np.r_[[((first_naive >= 0) & (first_naive < d)).mean() for d in day],
                                                    [((first_obf >= 0) & (first_obf < d)).mean() for d in day]],
            "Rule": ["Stop at the first p < 0.05"] * looks + ["O'Brien-Fleming boundaries"] * looks}),
        "naive": float((first_naive >= 0).mean()), "obf": float((first_obf >= 0).mean()),
    }


@st.cache_data
def audience(holdout: float, seed: int) -> dict:
    a = L.simulate_audience(800_000, holdout, np.random.default_rng(seed))
    return {"truth": a.true_incremental * 1400 / a.spend, "last_click": L.last_click(a)["roas"],
            "holdout": L.holdout_estimate(a), "spend": a.spend}


if not (OUT / "results.json").exists():
    st.error("No saved results yet. Run `python run_lab.py` first.")
    st.stop()

R = results()
st.title("Incrementality lab")
st.caption("How to plan marketing experiments and measure what a campaign really added, with every method "
           "checked on simulated data where the true answer is known. Built by Akitav Tewari, akitavtewari.com")

geo, did = R["geo_synthetic_control"], R["difference_in_differences"]
c1, c2, c3, c4 = st.columns(4)
stat(c1, "False positives when peeking daily", f"{R['power_and_peeking']['peeking_false_positive']:.0%}",
          "should be 5%")
stat(c2, "Sample saved by CUPED", f"{R['cuped']['sample_saving']:.0%}", "same answer, less noise")
stat(c3, "Last-click overstates return", f"{R['holdout_vs_last_click']['last_click_overstatement']:.1f}x",
          "vs a randomised holdout")
stat(c4, "Geo test 90% interval coverage", f"{geo['coverage_90']:.0%}",
          f"over {geo['reps']} simulated markets")

tabs = st.tabs(["Size a test", "Peeking", "Attribution vs holdout", "Geo test", "Staggered rollouts", "How it works"])

# ------------------------------------------------------------------ sizing
with tabs[0]:
    st.subheader("How many visitors does the test need?")
    a, b = st.columns([1, 1.3])
    with a:
        p0 = st.number_input("Current conversion rate (%)", 0.1, 50.0, 3.0, 0.1) / 100
        mde = st.number_input("Smallest relative lift worth detecting (%)", 1.0, 100.0, 10.0, 1.0) / 100
        power = st.select_slider("Power", [0.7, 0.75, 0.8, 0.85, 0.9, 0.95], 0.8)
        alpha = st.select_slider("Significance level (two-sided)", [0.01, 0.05, 0.1], 0.05)
        daily = st.number_input("Eligible visitors per day, both arms together", 100, 10_000_000, 8_000, 500)
        rho = st.slider("CUPED: correlation of the metric with the same customer's pre-period value", 0.0, 0.9,
                        0.0, 0.05, help="0 means no CUPED. With a correlation of rho, CUPED removes rho squared "
                                        "of the variance, so the test needs that much less traffic.")
    n = P.n_per_arm_proportion(p0, mde, alpha, power)
    n_cuped = int(np.ceil(n * (1 - rho ** 2)))
    with b:
        m1, m2 = st.columns(2)
        m1.metric("Visitors per arm", f"{n_cuped:,}", None if rho == 0 else f"{n_cuped - n:,} with CUPED",
                  delta_color="inverse")
        m2.metric("Days at this traffic", f"{np.ceil(2 * n_cuped / daily):,.0f}",
                  None if rho == 0 else f"{np.ceil(2 * n_cuped / daily) - np.ceil(2 * n / daily):,.0f} days",
                  delta_color="inverse")
        lifts = np.linspace(max(mde / 4, 0.005), mde * 2, 40)
        curve = pd.DataFrame({"Relative lift": lifts,
                              "Power": [P.power_proportion(p0, p0 * (1 + x), int(n_cuped / (1 - rho ** 2)), alpha)
                                        for x in lifts]})
        ch = alt.Chart(curve).mark_line(color=BLUE, strokeWidth=2).encode(
            x=alt.X("Relative lift", axis=alt.Axis(format="%")),
            y=alt.Y("Power", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("Relative lift", format=".1%"), alt.Tooltip("Power", format=".0%")])
        rule = alt.Chart(pd.DataFrame({"Power": [power]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(y="Power")
        st.altair_chart((ch + rule).properties(height=280, title="Chance of detecting each possible true lift"),
                        width="stretch")
    st.caption(f"In the lab's simulation, pre-period spend correlated {R['cuped']['rho']:.2f} with test-period "
               f"spend, and CUPED cut the noise by {R['cuped']['sample_saving']:.0%} without moving the average "
               "estimate. Formula: two-proportion z-test, normal approximation.")

# ------------------------------------------------------------------ peeking
with tabs[1]:
    st.subheader("What checking the results every day does to the false positive rate")
    a, b = st.columns([1, 2.2])
    with a:
        looks = st.select_slider("Number of looks before the planned end", [1, 2, 4, 7, 14, 28, 56], 28)
        st.caption("Every simulated test here is an A/A test: both arms are identical, so any 'winner' is "
                   "a false positive. 4,000 tests, 3% conversion, 53,211 visitors per arm.")
    pk = peeking(0.03, 53_211, looks)
    with b:
        m1, m2 = st.columns(2)
        m1.metric("Stop at the first p < 0.05", f"{pk['naive']:.1%}")
        m2.metric("O'Brien-Fleming boundaries", f"{pk['obf']:.1%}")
        if looks > 1:
            ch = alt.Chart(pk["curve"]).mark_line(strokeWidth=2).encode(
                x="Look:Q", y=alt.Y("Share wrongly called a winner:Q", axis=alt.Axis(format="%")),
                color=alt.Color("Rule:N", scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient="top")),
                tooltip=["Rule", "Look", alt.Tooltip("Share wrongly called a winner", format=".1%")])
            st.altair_chart(ch.properties(height=300), width="stretch")
    st.caption("O'Brien-Fleming sets a very high bar early (|z| above 11 on day 1 of 28) that falls to about "
               "2.1 at the end, so the overall false positive rate stays at 5% and the test can still stop "
               f"early. In the full simulation it kept {R['power_and_peeking']['obf_power']:.0%} power against "
               f"{R['power_and_peeking']['fixed_power']:.0%} for a fixed-length test, and stopped on day "
               f"{R['power_and_peeking']['obf_mean_stop_day']:.0f} on average when it found the effect.")

# ------------------------------------------------------------------ attribution
with tabs[2]:
    st.subheader("Retargeting: what last-click credit says, against a randomised holdout")
    a, b = st.columns([1, 2.2])
    with a:
        hold = st.slider("Share of the audience held out", 0.05, 0.40, 0.15, 0.05)
        seed = st.number_input("Simulation seed", 1, 999, 5)
        st.caption("800,000 people in the audience. Retargeting finds people who were likely to buy anyway, "
                   "so many of the conversions it gets credit for would have happened without it.")
    au = audience(hold, int(seed))
    h = au["holdout"]
    with b:
        m1, m2, m3 = st.columns(3)
        m1.metric("Last-click return per rupee", f"{au['last_click']:.2f}")
        stat(m2, "Holdout estimate", f"{h['iroas']:.2f}",
                  f"90% interval {h['iroas_interval'][0]:.2f} to {h['iroas_interval'][1]:.2f}")
        m3.metric("Truth (known in the simulation)", f"{au['truth']:.2f}")
        df = pd.DataFrame({"Method": ["Last-click attribution", "Holdout estimate", "Truth"],
                           "Return": [au["last_click"], h["iroas"], au["truth"]]})
        ch = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Method", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("Return", title="Revenue per rupee of spend"),
            color=alt.Color("Method", legend=None, scale=alt.Scale(
                domain=["Last-click attribution", "Holdout estimate", "Truth"], range=[ORANGE, BLUE, GREY])),
            tooltip=["Method", alt.Tooltip("Return", format=".2f")])
        st.altair_chart(ch.properties(height=200), width="stretch")
    hv = R["holdout_vs_last_click"]
    st.caption(f"A bigger holdout narrows the interval but costs the sales the held-out people would have added. "
               f"Over {hv['reps']} simulated campaigns with a 15% holdout, the 90% interval contained the truth "
               f"{hv['coverage_90']:.0%} of the time and last-click overstated the return {hv['last_click_overstatement']:.1f}x.")

# ------------------------------------------------------------------ geo
with tabs[3]:
    ex = geo["example"]
    st.subheader("A campaign in five cities, measured with synthetic control")
    m1, m2, m3, m4 = st.columns(4)
    stat(m1, "Estimated lift", f"{ex['lift']:.1%}", f"truth {ex['true_lift']:.0%}")
    m2.metric("90% interval", f"{ex['interval'][0]:.1%} to {ex['interval'][1]:.1%}")
    stat(m3, "Before-and-after says", f"{ex['before_after']:+.1%}", "Diwali was just before launch")
    stat(m4, "Return per rupee", f"{ex['iroas']:.2f}", f"truth {ex['true_iroas']:.2f}")
    s = table("geo_series.csv")
    s["date"] = pd.to_datetime(s["date"])
    long = s.melt("date", ["actual", "synthetic"], "Series", "Sales")
    long["Series"] = long["Series"].map({"actual": "Campaign cities", "synthetic": "Synthetic control"})
    long["Sales (Rs lakh)"] = long["Sales"] / 1e5
    start = s.loc[s["test"], "date"].min()
    band = alt.Chart(pd.DataFrame({"a": [start], "b": [s["date"].max()]})).mark_rect(color="#f1f3f4").encode(x="a", x2="b")
    line = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("date:T", title=None), y=alt.Y("Sales (Rs lakh):Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(range=[BLUE, GREY]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Series", alt.Tooltip("date:T"), alt.Tooltip("Sales (Rs lakh):Q", format=".2f")])
    st.altair_chart((band + line).properties(height=320), width="stretch")
    a, b = st.columns([1, 1.2])
    with a:
        st.markdown("**Cities in the synthetic control**")
        w = table("geo_weights.csv")
        w = w[w["weight"] > 0.005]
        st.dataframe(w.assign(weight=w["weight"].map("{:.0%}".format)).rename(columns={"city": "City", "weight": "Weight"}),
                     hide_index=True, width="stretch", height=260)
    with b:
        st.markdown("**Planning: chance a five-city test detects the lift**")
        pw = table("geo_power.csv").set_index("test_days")
        pw.index = [f"{d} days" for d in pw.index]
        pw.columns = [f"{float(c):.0%} lift" for c in pw.columns]
        st.dataframe(pw.map(lambda v: f"{v:.0%}"), width="stretch")
        st.caption(f"{geo['reps']} simulated markets per cell. 'Detects' means a placebo p-value below 0.10, so "
                   "the 0% column is the false alarm rate.")
    st.caption(f"Stress test: when the campaign cities grow far faster than every other city, no blend can keep "
               f"up and synthetic control overstated the lift by {geo['stress']['synth_bias']:.1%} on average. "
               "Check that some untreated cities look like the treated ones before trusting it.")

# ------------------------------------------------------------------ DiD
with tabs[4]:
    st.subheader("Free shipping switched on state by state: two-way fixed effects against Callaway-Sant'Anna")
    names = {"clean": "Parallel trends, one launch date", "trending": "Launch states already growing faster",
             "staggered": "Three launch waves, effect grows over time"}
    kind = st.radio("Scenario", list(names), format_func=names.get, horizontal=True, index=2)
    es = table("did_event_study.csv")
    es = es[es["scenario"] == kind].copy()
    es["Method"] = es["method"].map({"twfe_event_study": "TWFE event study", "callaway_santanna": "Callaway-Sant'Anna"})
    es["lo"], es["hi"] = es["estimate"] - 1.96 * es["se"], es["estimate"] + 1.96 * es["se"]
    base = alt.Chart(es).encode(x=alt.X("rel_week:Q", title="Weeks since launch"))
    pts = base.mark_point(filled=True, size=40).encode(
        y=alt.Y("estimate:Q", title="Effect on log weekly orders"),
        color=alt.Color("Method:N", scale=alt.Scale(range=[BLUE, GREY]), legend=alt.Legend(orient="top", title=None)),
        xOffset=alt.XOffset("Method:N"),
        tooltip=["Method", "rel_week", alt.Tooltip("estimate", format=".3f"), alt.Tooltip("truth", format=".3f")])
    bars = base.mark_rule(opacity=0.5).encode(
        y="lo:Q", y2="hi:Q", xOffset=alt.XOffset("Method:N"),
        color=alt.Color("Method:N", scale=alt.Scale(range=[BLUE, GREY]), legend=alt.Legend(orient="top", title=None)))
    truth = alt.Chart(es[es["method"] == "callaway_santanna"]).mark_line(strokeDash=[4, 4], color=INK).encode(
        x="rel_week:Q", y="truth:Q")
    st.altair_chart((bars + pts + truth).properties(height=320), width="stretch")
    st.caption("Dashed line: the true effect. Bars: 95% intervals.")
    exd = did["examples"][kind]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True average effect", f"{exd['true_att']:.3f}")
    m2.metric("Static TWFE", f"{exd['twfe']['estimate']:.3f}")
    m3.metric("Callaway-Sant'Anna", f"{exd['callaway_santanna']:.3f}")
    stat(m4, "Pre-trend test p-value", f"{exd['pretrend_p_bootstrap']:.2f}", "wild cluster bootstrap")
    mc = pd.DataFrame(did["monte_carlo"]).T.loc[list(names)]
    err = (lambda v: "0.000" if abs(v) < 0.0005 else f"{v:+.3f}")
    show = pd.DataFrame({
        "Scenario": [names[k] for k in mc.index],
        "TWFE error": mc["twfe_bias"].map(err),
        "TWFE coverage": mc["twfe_covered"].map("{:.0%}".format),
        "C-S error": mc["cs_bias"].map(err),
        "C-S coverage": mc["cs_covered"].map("{:.0%}".format),
        "Pre-trend flagged, bootstrap": mc["pretrend_reject"].map("{:.0%}".format),
        "Pre-trend flagged, usual test": mc["pretrend_reject_naive"].map("{:.0%}".format)})
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption(f"{did['reps']} simulated panels per scenario. Error: average estimate minus the truth. Coverage: share "
               "of 95% intervals that contain the truth. With trends truly parallel, the pre-trend test should flag about "
               "5% of panels; with only 28 states the usual clustered Wald test flags far more, the wild cluster "
               "bootstrap does not.")

# ------------------------------------------------------------------ about
with tabs[5]:
    st.markdown("""
**What this is.** A set of experiment design and causal inference methods, each tested on simulated data where
the right answer is known. Each method is run hundreds of times on fresh simulated data to check
that it finds the right answer on average and that its intervals are as reliable as they claim.

| Question | Method | Where it is used |
|---|---|---|
| How long must the A/B test run? | Two-proportion power analysis, CUPED | Any website or app test |
| Can we stop early? | O'Brien-Fleming group sequential boundaries | Tests checked while running |
| Did retargeting pay for itself? | Randomised holdout, incremental return per rupee | Paid media, CRM |
| Did a city-level campaign work? | Synthetic control with placebo inference | TV, outdoor, regional launches |
| Did a feature rolled out state by state work? | Event study, Callaway-Sant'Anna | Staggered rollouts |

**The data is simulated**, on purpose: with real data the true effect is unknown, so there is no way to tell
whether a method got it right. Every simulation is seeded and reproducible with `python run_lab.py`.

Code: [github.com/Akitav-Tewari/incrementality-lab](https://github.com/Akitav-Tewari/incrementality-lab)
""")
