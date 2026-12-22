"""The five studies. Each runs a worked example, then checks the method over many simulated
experiments where the true effect is known. run_lab.py calls them at full size; the tests
call them small."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cuped as C
from . import did as D
from . import geo as G
from . import lift as L
from . import power as P
from . import states as ST
from . import synth as S


def study_power(sims: int, seed: int = 1, p0: float = 0.03, mde: float = 0.10, days: int = 28) -> dict:
    """Sample size for a checkout test, its real error rates, and what daily peeking does."""
    rng = np.random.default_rng(seed)
    n = P.n_per_arm_proportion(p0, mde)
    z_null = P.simulate_fixed(p0, p0, n, sims, rng)
    z_alt = P.simulate_fixed(p0, p0 * (1 + mde), n, sims, rng)
    bounds = P.obrien_fleming(days)
    looks_null = P.simulate_daily_looks(p0, p0, n, days, sims, rng)
    looks_alt = P.simulate_daily_looks(p0, p0 * (1 + mde), n, days, sims, rng)
    naive = np.full(days, 1.96)
    first_null_naive = P.first_crossing(looks_null, naive)
    first_null_obf = P.first_crossing(looks_null, bounds)
    first_alt_obf = P.first_crossing(looks_alt, bounds)
    day = np.arange(1, days + 1)
    curve = pd.DataFrame({
        "day": day,
        "peeking_daily": [((first_null_naive >= 0) & (first_null_naive < d)).mean() for d in day],
        "obrien_fleming": [((first_null_obf >= 0) & (first_null_obf < d)).mean() for d in day],
        "boundary": bounds,
    })
    stopped = first_alt_obf[first_alt_obf >= 0] + 1
    return {
        "baseline_rate": p0, "relative_mde": mde, "days": days, "n_per_arm": n,
        "fixed_false_positive": float((np.abs(z_null) >= 1.96).mean()),
        "fixed_power": float((np.abs(z_alt) >= 1.96).mean()),
        "formula_power": P.power_proportion(p0, p0 * (1 + mde), n),
        "peeking_false_positive": float((first_null_naive >= 0).mean()),
        "obf_false_positive": float((first_null_obf >= 0).mean()),
        "obf_power": float((first_alt_obf >= 0).mean()),
        "obf_mean_stop_day": float(stopped.mean()),
        "obf_first_boundary": float(bounds[0]), "obf_last_boundary": float(bounds[-1]),
        "sims": sims, "curve": curve,
    }


def study_cuped(reps: int, n_per_arm: int = 60_000, effect: float = 0.035, seed: int = 3) -> dict:
    """Plain difference in means versus CUPED on the same simulated experiments."""
    rng = np.random.default_rng(seed)
    y, x, _ = C.simulate_users(150_000, 0.0, rng)
    rho = float(np.corrcoef(x, y)[0, 1])
    # expected spend per control customer: rate x days x basket x order-level noise
    true_effect = 0.035 * 14 * 780 * np.exp(0.35 ** 2 / 2) * np.exp(0.25 ** 2 / 2) * effect
    rows = []
    for _ in range(reps):
        y, x, t = C.simulate_users(n_per_arm, effect, rng)
        rows.append((*C.diff_in_means(y, t), *C.cuped_effect(y, x, t)))
    r = pd.DataFrame(rows, columns=["naive", "naive_se", "cuped", "cuped_se"])
    out = {"n_per_arm": n_per_arm, "relative_effect": effect, "true_effect": float(true_effect), "rho": rho,
           "reps": reps, "estimates": r}
    for m in ("naive", "cuped"):
        e, s = r[m], r[f"{m}_se"]
        out[m] = {"mean": float(e.mean()), "sd": float(e.std()), "mean_se": float(s.mean()),
                  "coverage": float((np.abs(e - true_effect) <= 1.96 * s).mean()),
                  "power": float((np.abs(e / s) >= 1.96).mean())}
    # Variance of the CUPED estimate relative to the plain one, from the average standard errors
    # (steadier than the ratio of the simulated spreads, which is shown alongside).
    out["variance_ratio"] = float((r["cuped_se"].mean() / r["naive_se"].mean()) ** 2)
    out["variance_ratio_simulated"] = float((r["cuped"].std() / r["naive"].std()) ** 2)
    out["sample_saving"] = 1 - out["variance_ratio"]
    return out


def study_holdout(reps: int, n: int = 800_000, holdout: float = 0.15, seed: int = 5) -> dict:
    """Last-click attribution versus a randomised holdout for a retargeting campaign."""
    rng = np.random.default_rng(seed)
    a = L.simulate_audience(n, holdout, rng)
    example = {"spend": a.spend, "true_incremental_conversions": a.true_incremental,
               "true_iroas": a.true_incremental * 1400 / a.spend,
               "last_click": L.last_click(a), "holdout": L.holdout_estimate(a),
               "control_rate": float(a.converted[~a.treated].mean())}
    est, cover, detect, lc = [], [], [], []
    for _ in range(reps):
        a = L.simulate_audience(n, holdout, rng)
        h = L.holdout_estimate(a)
        truth = a.true_incremental * 1400 / a.spend
        est.append(h["iroas"] - truth)
        cover.append(h["iroas_interval"][0] <= truth <= h["iroas_interval"][1])
        detect.append(h["conversions_interval"][0] > 0)
        lc.append(L.last_click(a)["roas"] / truth)
    return {"audience": n, "holdout_share": holdout, "example": example, "reps": reps,
            "iroas_bias": float(np.mean(est)), "iroas_error_sd": float(np.std(est)),
            "coverage_90": float(np.mean(cover)), "detection_rate": float(np.mean(detect)),
            "last_click_overstatement": float(np.mean(lc))}


def _geo_one(seed: int, test_days: int, lift: float, groups: int):
    panel = G.simulate(seed=seed, test_days=test_days, lift=lift)
    s = panel.sales
    target = s[panel.treated].sum(axis=1).values
    donors = s.drop(columns=panel.treated)
    fit = S.synth(target, donors.values, panel.pre, panel.post)
    placebos = S.placebo_lifts(donors.values, panel.pre, panel.post, len(panel.treated), groups,
                               np.random.default_rng(seed + 1))
    return panel, donors, fit, placebos


def study_geo(reps: int, groups: int = 300, seed: int = 7) -> dict:
    """Synthetic control for a five-city campaign, against before-and-after and plain DiD."""
    panel, donors, fit, placebos = _geo_one(seed, 28, 0.06, 1000)
    inf = S.placebo_inference(fit.lift, placebos)
    naive = G.naive_estimates(panel)
    series = pd.DataFrame({"date": panel.sales.index, "actual": fit.actual, "synthetic": fit.synthetic,
                           "test": panel.post})
    weights = pd.Series(fit.weights, index=donors.columns).sort_values(ascending=False)
    example = {"true_lift": panel.true_lift, "lift": fit.lift, "interval": inf["interval"], "p_value": inf["p_value"],
               "pre_fit_error": fit.pre_fit_error, "incremental_revenue": fit.incremental,
               "true_incremental_revenue": panel.true_incremental, "spend": panel.spend,
               "iroas": fit.incremental / panel.spend, "true_iroas": panel.true_incremental / panel.spend,
               "before_after": naive["before_after"], "diff_in_diff": naive["diff_in_diff"],
               "treated": panel.treated, "test_start": str(panel.sales.index[panel.post][0].date()),
               "test_days": int(panel.post.sum()), "placebo_groups": int(placebos.size)}

    # Monte Carlo: new worlds, the same design. The lift scales the treated cities' test-period
    # sales, so an estimate at any true lift L follows from the no-lift estimate e0:
    # (1 + L)(1 + e0) - 1. The placebo distribution does not depend on L.
    lifts = [0.0, 0.02, 0.03, 0.04, 0.06, 0.08]
    rows = []
    for length in (14, 28, 42):
        for r in range(reps):
            p, d, f0, pl = _geo_one(10_000 + r, length, 0.0, groups)
            nv = G.naive_estimates(p)
            for lift in lifts:
                est = (1 + lift) * (1 + f0.lift) - 1
                inf = S.placebo_inference(est, pl)
                rows.append({"test_days": length, "true_lift": lift, "estimate": est,
                             "covered": inf["interval"][0] <= lift <= inf["interval"][1],
                             "detected": inf["p_value"] < 0.10,
                             "before_after": (1 + lift) * (1 + nv["before_after"]) - 1,
                             "diff_in_diff": (1 + lift) * (1 + nv["diff_in_diff"]) - 1})
    mc = pd.DataFrame(rows)

    # Stress test: the campaign cities grow so much faster that no blend of the others keeps up.
    stress = []
    for r in range(reps):
        p = G.simulate(seed=20_000 + r, lift=0.0, growth_boost=0.15)
        f = S.synth(p.sales[p.treated].sum(axis=1).values, p.sales.drop(columns=p.treated).values, p.pre, p.post)
        stress.append((f.lift, f.pre_fit_error, G.naive_estimates(p)["diff_in_diff"]))
    stress = pd.DataFrame(stress, columns=["synth", "pre_fit_error", "diff_in_diff"])
    at6 = mc[(mc.test_days == 28) & (mc.true_lift == 0.06)]
    summary = {m: {"mean": float(at6[m].mean()), "sd": float(at6[m].std())}
               for m in ("estimate", "before_after", "diff_in_diff")}
    power = mc.groupby(["test_days", "true_lift"])["detected"].mean().unstack()
    return {"example": example, "series": series, "weights": weights, "placebos": placebos,
            "reps": reps, "mc_at_6pct": summary, "coverage_90": float(at6["covered"].mean()),
            "false_positive_rate": float(mc[(mc.test_days == 28) & (mc.true_lift == 0)]["detected"].mean()),
            "power": power, "mc": mc,
            "stress": {"growth_boost": 0.15, "synth_bias": float(stress["synth"].mean()),
                       "synth_sd": float(stress["synth"].std()),
                       "diff_in_diff_bias": float(stress["diff_in_diff"].mean()),
                       "pre_fit_error": float(stress["pre_fit_error"].mean())}}


def study_did(reps: int, boot: int, seed: int = 7) -> dict:
    """TWFE, the event-study pre-trend test and Callaway-Sant'Anna on three versions of the world."""
    rng = np.random.default_rng(seed)
    examples = {}
    for kind in ("clean", "trending", "staggered"):
        df, true = ST.simulate(kind, seed=seed)
        es = D.event_study(df, boot=499, rng=rng)
        cs = D.callaway_santanna(df)
        cs_se = D.cs_bootstrap(df, 499, rng)
        truth_path = ST.effect_path(np.arange(-8, 13), kind)
        examples[kind] = {"true_att": true, "twfe": D.twfe(df), "event_study": es, "cs": cs, "cs_se": cs_se,
                          "true_path": pd.Series(truth_path, index=np.arange(-8, 13))}
    mc = {}
    for kind in ("clean", "trending", "staggered"):
        rows = []
        for r in range(reps):
            df, true = ST.simulate(kind, seed=5000 + r)
            tw = D.twfe(df)
            cs = D.callaway_santanna(df)
            row = {"true": true, "twfe": tw["estimate"], "twfe_covered": abs(tw["estimate"] - true) <= 1.96 * tw["se"],
                   "cs": cs["overall"]}
            if boot:
                se = D.cs_bootstrap(df, boot, rng)["overall_se"]
                row["cs_covered"] = abs(cs["overall"] - true) <= 1.96 * se
                es = D.event_study(df, boot=boot, rng=rng)
                row["pretrend_reject"] = es["pretrend_p"] < 0.05
                row["pretrend_reject_naive"] = es["pretrend_p_naive"] < 0.05
            rows.append(row)
        m = pd.DataFrame(rows)
        mc[kind] = {c: float(m[c].mean()) for c in m.columns}
        mc[kind]["twfe_bias"] = float((m["twfe"] - m["true"]).mean())
        mc[kind]["cs_bias"] = float((m["cs"] - m["true"]).mean())
    return {"examples": examples, "mc": mc, "reps": reps, "boot": boot}
