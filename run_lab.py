"""Run every study, save the numbers to outputs/ and draw the charts in reports/figures/.

    python run_lab.py            full size, about three minutes on a laptop
    python run_lab.py --quick    small version for a smoke test, under a minute
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab import studies  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "reports" / "figures"
BLUE, ORANGE, GREY, LIGHT, INK, MUTED = "#257de0", "#f47230", "#9aa0a6", "#dadce0", "#1f2328", "#5f6368"

SIZES = {
    "full": {"power": 20_000, "cuped": 1_000, "holdout": 200, "geo": 200, "geo_groups": 300, "did": 300, "boot": 199},
    "quick": {"power": 2_000, "cuped": 40, "holdout": 10, "geo": 8, "geo_groups": 60, "did": 10, "boot": 49},
}


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LIGHT)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=grid, color="#eceff1", linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, text, sub):
    # fig.text rather than suptitle, so tight_layout does not reserve extra room above the panels
    fig.text(0.01, 0.975, text, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.015, sub, fontsize=9, color=MUTED)


def layout(fig, bottom=0.05):
    fig.tight_layout(rect=(0, bottom, 1, 0.9))


def pct(ax, axis="y", dp=0):
    f = (lambda v, _: f"{v:.{dp}%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


# ---------------------------------------------------------------- charts

def chart_peeking(r):
    c = r["curve"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    a1.plot(c["day"], c["peeking_daily"], color=ORANGE, lw=2)
    a1.plot(c["day"], c["obrien_fleming"], color=BLUE, lw=2)
    a1.axhline(0.05, color=GREY, lw=1, ls="--")
    a1.text(28.4, c["peeking_daily"].iloc[-1], f"Check daily, stop at p < 0.05: {r['peeking_false_positive']:.0%}",
            color=INK, fontsize=9, va="center")
    a1.text(28.4, c["obrien_fleming"].iloc[-1] - 0.012, f"O'Brien-Fleming: {r['obf_false_positive']:.1%}",
            color=INK, fontsize=9, va="center")
    a1.set_xlim(1, 46)
    a1.set_xticks([1, 7, 14, 21, 28])
    a1.set_xlabel("Day of the test", color=MUTED, fontsize=9)
    pct(a1)
    a1.set_title("Share of A/A tests wrongly called a winner, by day", loc="left", fontsize=11, color=INK)
    style(a1)

    a2.plot(c["day"], c["boundary"], color=BLUE, lw=2)
    a2.plot([1, 28], [1.96, 1.96], color=ORANGE, lw=2)
    a2.text(28.4, 1.75, "Usual line, 1.96", color=INK, fontsize=9, va="center")
    a2.text(28.4, r["obf_last_boundary"] + 0.5, f"O'Brien-Fleming\n{r['obf_first_boundary']:.1f} on day 1,\n"
            f"{r['obf_last_boundary']:.2f} on day 28", color=INK, fontsize=9, va="bottom")
    a2.set_xlim(1, 40)
    a2.set_ylim(0, 12)
    a2.set_xticks([1, 7, 14, 21, 28])
    a2.set_xlabel("Day of the test", color=MUTED, fontsize=9)
    a2.set_title("How large |z| must be to stop on that day", loc="left", fontsize=11, color=INK)
    style(a2)
    title(fig, "Peeking every day turns a 5% false positive rate into "
          f"{r['peeking_false_positive']:.0%}",
          f"{r['sims']:,} simulated tests with no real difference, {r['n_per_arm']:,} visitors per arm, "
          f"3% conversion, results checked once a day for {r['days']} days.")
    layout(fig, 0.04)
    fig.savefig(FIG / "peeking.png", dpi=160)
    plt.close(fig)


def chart_cuped(r):
    from scipy.stats import gaussian_kde
    e = r["estimates"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    lo, hi = np.percentile(np.r_[e["naive"], e["cuped"]], [0.2, 99.8])
    grid = np.linspace(lo, hi, 400)
    dn, dc = gaussian_kde(e["naive"])(grid), gaussian_kde(e["cuped"])(grid)
    ax.fill_between(grid, dn, color=GREY, alpha=0.35, linewidth=0)
    ax.plot(grid, dn, color=GREY, lw=1.5)
    ax.plot(grid, dc, color=BLUE, lw=2.2)
    ax.axvline(r["true_effect"], color=INK, lw=1, ls="--")
    top = max(dn.max(), dc.max())
    ax.set_ylim(0, top * 1.18)
    ax.text(r["true_effect"] + 0.2, top * 1.12, f"True effect Rs {r['true_effect']:.1f}", fontsize=9, color=INK, va="top")
    n, c = r["naive"], r["cuped"]
    i = np.argmin(np.abs(grid - (r["true_effect"] + 1.25 * n["sd"])))
    ax.annotate(f"Plain difference in means: sd Rs {n['sd']:.1f},\ndetects the effect {n['power']:.0%} of the time",
                xy=(grid[i], dn[i]), xytext=(grid[i] + 1.5, dn[i] + top * 0.25), fontsize=9, color=MUTED,
                arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8})
    j = np.argmin(np.abs(grid - (r["true_effect"] - 1.0 * c["sd"])))
    ax.annotate(f"CUPED: sd Rs {c['sd']:.1f},\ndetects the effect {c['power']:.0%} of the time",
                xy=(grid[j], dc[j]), xytext=(lo + 0.3, top * 0.95), fontsize=9, color=BLUE,
                arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 0.8})
    ax.set_xlabel("Estimated extra spend per customer over the 14-day test (Rs)", color=MUTED, fontsize=9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    style(ax, grid="x")
    title(fig, f"CUPED reaches the same precision with {r['sample_saving']:.0%} fewer customers",
          f"Estimates from {r['reps']:,} simulated experiments, {r['n_per_arm']:,} customers per arm. Pre-period spend "
          f"correlates {r['rho']:.2f} with test-period spend, so CUPED removes about {r['rho'] ** 2:.0%} of the variance.")
    layout(fig, 0.04)
    fig.savefig(FIG / "cuped.png", dpi=160)
    plt.close(fig)


def chart_holdout(r):
    ex = r["example"]
    h = ex["holdout"]
    rows = [("Last-click attribution", ex["last_click"]["roas"], None, ORANGE),
            ("Holdout test estimate", h["iroas"], h["iroas_interval"], BLUE),
            ("Truth (known in the simulation)", ex["true_iroas"], None, GREY)]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (label, v, ci, colour) in enumerate(rows):
        ax.barh(i, v, height=0.5, color=colour, edgecolor="white", linewidth=2)
        text = f"{v:.2f}" if ci is None else f"{v:.2f}  (90% interval {ci[0]:.2f} to {ci[1]:.2f})"
        if ci is not None:
            ax.errorbar(v, i, xerr=[[v - ci[0]], [ci[1] - v]], color=INK, capsize=4, lw=1)
        ax.text(max(v, ci[1] if ci else v) + 0.12, i, text, va="center", fontsize=10, color=INK)
    ax.set_yticks(range(3), [x[0] for x in rows], fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(ex["last_click"]["roas"], h["iroas_interval"][1]) * 1.45)
    ax.set_xlabel("Revenue per rupee of spend", color=MUTED, fontsize=9)
    style(ax, grid="x")
    title(fig, f"Last-click credit overstates the retargeting campaign's return {r['last_click_overstatement']:.1f}x",
          f"Simulated audience of {r['audience']:,}, {r['holdout_share']:.0%} held out at random. Over {r['reps']} "
          f"repeats the holdout's 90% interval contained the truth {r['coverage_90']:.0%} of the time.")
    layout(fig, 0.05)
    fig.savefig(FIG / "attribution_vs_holdout.png", dpi=160)
    plt.close(fig)


def chart_geo(r):
    ex, s = r["example"], r["series"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
    roll = s.set_index("date")[["actual", "synthetic"]].rolling(7, center=True, min_periods=4).mean() / 1e5
    a1.plot(roll.index, roll["synthetic"], color=GREY, lw=2)
    a1.plot(roll.index, roll["actual"], color=BLUE, lw=2)
    start = pd.Timestamp(ex["test_start"])
    a1.axvspan(start, s["date"].iloc[-1], color="#f1f3f4", zorder=0)
    a1.text(start, a1.get_ylim()[1], " Campaign", va="top", fontsize=9, color=MUTED)
    last = roll.dropna().iloc[-1]
    end = roll.dropna().index[-1]
    a1.text(end + pd.Timedelta(days=3), last["actual"], "Campaign\ncities", color=BLUE, fontsize=9, va="center")
    a1.text(end + pd.Timedelta(days=3), last["synthetic"], "Synthetic\ncontrol", color=MUTED, fontsize=9, va="center")
    a1.set_xlim(s["date"].iloc[0], end + pd.Timedelta(days=30))
    import matplotlib.dates as mdates
    a1.xaxis.set_major_locator(mdates.MonthLocator())
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    a1.set_ylabel("Daily sales, Rs lakh (7-day average)", color=MUTED, fontsize=9)
    a1.set_title("Five campaign cities against a weighted blend of 35 others", loc="left", fontsize=11, color=INK)
    style(a1)

    a2.hist(r["placebos"], bins=40, color=LIGHT, edgecolor="white")
    a2.axvline(ex["lift"], color=BLUE, lw=2)
    a2.axvline(ex["true_lift"], color=INK, lw=1, ls="--")
    a2.text(ex["lift"], a2.get_ylim()[1] * 0.95, f"  Estimate {ex['lift']:.1%}\n  p = {ex['p_value']:.3f}",
            color=BLUE, fontsize=9, va="top")
    a2.set_yticks([])
    a2.spines["left"].set_visible(False)
    pct(a2, "x")
    a2.set_xlabel("Estimated lift", color=MUTED, fontsize=9)
    a2.set_title(f"Lifts for {ex['placebo_groups']:,} placebo groups (no campaign)", loc="left", fontsize=11, color=INK)
    style(a2, grid="x")
    title(fig, f"Synthetic control recovers a {ex['true_lift']:.0%} lift: estimate {ex['lift']:.1%}, "
          f"90% interval {ex['interval'][0]:.1%} to {ex['interval'][1]:.1%}",
          f"Simulated daily sales for 40 Indian cities. Before-and-after says {ex['before_after']:+.1%} because "
          "Diwali falls in the weeks before launch. Dashed line: the true lift.")
    layout(fig, 0.04)
    fig.savefig(FIG / "geo_synthetic_control.png", dpi=160)
    plt.close(fig)


def chart_geo_power(r):
    p = r["power"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    colours = {14: "#a8cbf3", 28: BLUE, 42: "#0b4f9c"}
    for days, row in p.iterrows():
        ax.plot(row.index, row.values, color=colours[days], lw=2, marker="o", ms=5, label=f"{days}-day test")
    ax.axhline(0.8, color=GREY, lw=1, ls="--")
    ax.text(0.0005, 0.815, "80%", color=MUTED, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_xlim(-0.003, 0.083)
    ax.set_ylim(0, 1.04)
    pct(ax)
    pct(ax, "x")
    ax.set_xlabel("True lift from the campaign", color=MUTED, fontsize=9)
    ax.set_ylabel("Share of tests that detect it", color=MUTED, fontsize=9)
    style(ax)
    title(fig, "How big a lift a five-city geo test can detect",
          f"{r['reps']} simulated markets per test length. 'Detect' means a placebo p-value below 0.10. "
          "At zero lift, the line shows the false alarm rate.")
    layout(fig, 0.05)
    fig.savefig(FIG / "geo_power.png", dpi=160)
    plt.close(fig)


def chart_did(r):
    ex = r["examples"]["staggered"]
    es, cs, se = ex["event_study"], ex["cs"]["by_rel"], ex["cs_se"]["by_rel_se"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    truth = ex["true_path"]
    a1.plot(truth.index, truth.values, color=INK, lw=1, ls="--", label="True effect")
    k = es["estimate"].index.values
    a1.errorbar(k - 0.15, es["estimate"].values, yerr=1.96 * es["se"].values, fmt="o", ms=4, color=GREY,
                ecolor=LIGHT, capsize=0, label="TWFE event study")
    a1.errorbar(cs.index.values + 0.15, cs.values, yerr=1.96 * se.reindex(cs.index).values, fmt="o", ms=4,
                color=BLUE, ecolor="#a8cbf3", capsize=0, label="Callaway-Sant'Anna")
    a1.axvline(-0.5, color=LIGHT, lw=1)
    a1.axhline(0, color=LIGHT, lw=1)
    a1.legend(loc="upper left", frameon=False, fontsize=9)
    a1.set_xlim(-8.6, 12.6)
    a1.set_xticks(range(-8, 13, 2))
    a1.set_xlabel("Weeks since free shipping started", color=MUTED, fontsize=9)
    a1.set_ylabel("Effect on log weekly orders", color=MUTED, fontsize=9)
    a1.set_title("One simulated rollout in three waves, with 95% intervals", loc="left", fontsize=11, color=INK)
    style(a1)

    mc = r["mc"]
    labels = [("clean", "Parallel trends,\none launch date"), ("trending", "Launch states\nalready growing faster"),
              ("staggered", "Three launch waves,\neffect grows")]
    for i, (key, lab) in enumerate(labels):
        for off, col, name in ((-0.18, GREY, "twfe"), (0.18, BLUE, "cs")):
            v = mc[key][f"{name}_bias"]
            a2.barh(i + off, v, height=0.32, color=col, edgecolor="white", linewidth=2)
            label = "0.000" if abs(v) < 0.0005 else f"{v:+.3f}"
            a2.text(v + (0.002 if v >= 0 else -0.002), i + off, label, va="center",
                    ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    a2.set_yticks(range(3), [x[1] for x in labels], fontsize=9, color=INK)
    a2.invert_yaxis()
    a2.axvline(0, color=INK, lw=1)
    a2.set_xlim(-0.04, 0.085)
    a2.set_xlabel("Average error in the overall effect (log points)", color=MUTED, fontsize=9)
    a2.set_title(f"Average error over {r['reps']} simulated panels", loc="left", fontsize=11, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    a2.legend(handles, ["Static TWFE", "Callaway-Sant'Anna"], loc="lower right", frameon=False, fontsize=9)
    style(a2, grid="x")
    title(fig, "With staggered launches, plain two-way fixed effects understates the effect",
          "Simulated weekly orders for 28 Indian states. Neither method fixes states that were already "
          "growing faster: that needs a pre-trend check before trusting either.")
    layout(fig, 0.04)
    fig.savefig(FIG / "did_event_study.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- outputs

def clean(o):
    """Make the study results JSON-friendly, leaving out bulky tables."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not isinstance(v, (pd.DataFrame, pd.Series, np.ndarray))}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n = SIZES["quick" if args.quick else "full"]
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    timings = {}

    def timed(name, f, *a, **k):
        t = time.time()
        r = f(*a, **k)
        timings[name] = round(time.time() - t, 1)
        print(f"{name:<8} {timings[name]:>6.1f}s")
        return r

    power = timed("power", studies.study_power, n["power"])
    cuped = timed("cuped", studies.study_cuped, n["cuped"])
    holdout = timed("holdout", studies.study_holdout, n["holdout"])
    geo = timed("geo", studies.study_geo, n["geo"], groups=n["geo_groups"])
    did = timed("did", studies.study_did, n["did"], n["boot"])

    power["curve"].to_csv(OUT / "peeking_by_day.csv", index=False)
    cuped["estimates"].to_csv(OUT / "cuped_estimates.csv", index=False)
    geo["series"].to_csv(OUT / "geo_series.csv", index=False)
    geo["weights"].rename("weight").to_csv(OUT / "geo_weights.csv", index_label="city")
    geo["power"].to_csv(OUT / "geo_power.csv")
    geo["mc"].to_csv(OUT / "geo_monte_carlo.csv", index=False)
    rows = []
    for kind, ex in did["examples"].items():
        es = ex["event_study"]
        for k in es["estimate"].index:
            rows.append({"scenario": kind, "rel_week": k, "method": "twfe_event_study",
                         "estimate": es["estimate"][k], "se": es["se"][k], "truth": ex["true_path"].get(k, np.nan)})
        for k, v in ex["cs"]["by_rel"].items():
            rows.append({"scenario": kind, "rel_week": k, "method": "callaway_santanna", "estimate": v,
                         "se": ex["cs_se"]["by_rel_se"].get(k, np.nan), "truth": ex["true_path"].get(k, np.nan)})
    pd.DataFrame(rows).to_csv(OUT / "did_event_study.csv", index=False)

    did_examples = {}
    for kind, ex in did["examples"].items():
        did_examples[kind] = {"true_att": ex["true_att"], "twfe": ex["twfe"],
                              "callaway_santanna": ex["cs"]["overall"], "cs_se": ex["cs_se"]["overall_se"],
                              "pretrend_p_bootstrap": ex["event_study"]["pretrend_p"],
                              "pretrend_p_naive": ex["event_study"]["pretrend_p_naive"]}
    summary = {
        "mode": "quick" if args.quick else "full",
        "power_and_peeking": power,
        "cuped": cuped,
        "holdout_vs_last_click": holdout,
        "geo_synthetic_control": {**geo, "weights": geo["weights"].head(8).round(3).to_dict(),
                                  "power": {str(k): v for k, v in geo["power"].round(3).T.to_dict().items()}},
        "difference_in_differences": {"examples": did_examples, "monte_carlo": did["mc"], "reps": did["reps"],
                                      "bootstrap_draws": did["boot"]},
        "seconds": timings,
    }
    (OUT / "results.json").write_text(json.dumps(clean(summary), indent=2))

    chart_peeking(power)
    chart_cuped(cuped)
    chart_holdout(holdout)
    chart_geo(geo)
    chart_geo_power(geo)
    chart_did(did)
    print("wrote", OUT / "results.json", "and", len(list(FIG.glob("*.png"))), "charts")


if __name__ == "__main__":
    main()
