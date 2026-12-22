"""Difference-in-differences: the standard regression, an event study, and a staggered fix.

Setting: free shipping is switched on in some states and not others, and we want its effect
on weekly orders (in logs, so effects read roughly as percentages).

* Two-way fixed effects (TWFE) regresses the outcome on state and week effects plus a
  treated-and-after dummy. It is right when every treated state starts at once and trends
  would otherwise have been parallel.
* The event study replaces the single dummy with one per week relative to launch. Effects
  before launch should be zero; if they are not, parallel trends fail and so does DiD.
* When states switch on at different times and the effect grows, TWFE quietly uses states
  that were treated earlier as controls for those treated later, and its estimate is pulled
  towards zero or worse. Callaway and Sant'Anna (2021) avoid that by comparing each launch
  cohort only with states that are never treated, then averaging those clean comparisons.

Standard errors are clustered by state; the Callaway-Sant'Anna intervals use a bootstrap that
resamples whole states. The pre-trend test uses a wild cluster bootstrap, because with 28
states the usual clustered Wald test raises false alarms far too often.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

NEVER = 10_000   # cohort value for states that are never treated


def _cluster_vcov(x: np.ndarray, resid: np.ndarray, groups: np.ndarray, xtx_inv: np.ndarray,
                  rank: int | None = None) -> np.ndarray:
    """Cluster-robust covariance with the usual small-sample factor, G/(G-1) x (N-1)/(N-K)."""
    n = x.shape[0]
    ids, inv = np.unique(groups, return_inverse=True)
    scores = np.zeros((len(ids), x.shape[1]))
    np.add.at(scores, inv, x * resid[:, None])
    meat = scores.T @ scores
    g = len(ids)
    rank = np.linalg.matrix_rank(x) if rank is None else rank
    return g / (g - 1) * (n - 1) / (n - rank) * xtx_inv @ meat @ xtx_inv


def _design(df: pd.DataFrame, extra: pd.DataFrame) -> tuple[np.ndarray, list]:
    units = pd.get_dummies(df["state"], drop_first=False, dtype=float)
    weeks = pd.get_dummies(df["week"], drop_first=True, dtype=float)
    x = pd.concat([extra.reset_index(drop=True), units.reset_index(drop=True), weeks.reset_index(drop=True)], axis=1)
    return x.values, list(extra.columns)


def ols_cluster(y: np.ndarray, x: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    v = _cluster_vcov(x, y - x @ beta, groups, xtx_inv)
    return beta, v


def twfe(df: pd.DataFrame) -> dict:
    """Static TWFE: log_orders on a treated-and-after dummy with state and week effects."""
    d = (df["week"] >= df["cohort"]).astype(float).rename("treated_after").to_frame()
    x, names = _design(df, d)
    beta, v = ols_cluster(df["log_orders"].values, x, df["state"].values)
    return {"estimate": float(beta[0]), "se": float(np.sqrt(v[0, 0]))}


def _wald(beta, v, idx) -> float:
    b, vv = beta[idx], v[np.ix_(idx, idx)]
    return float(b @ np.linalg.pinv(vv) @ b)


def _wild_bootstrap_p(x, y, groups, xtx_inv, rank, idx, observed, boot, rng) -> float:
    """Wild cluster bootstrap p-value for the Wald test that the coefficients in idx are zero.

    All bootstrap samples are built and tested at once, as columns of one matrix.
    """
    n = len(y)
    keep = [i for i in range(x.shape[1]) if i not in set(idx)]
    xr = x[:, keep]
    fitted_r = xr @ (np.linalg.pinv(xr.T @ xr) @ xr.T @ y)
    resid_r = y - fitted_r
    ids, inv = np.unique(groups, return_inverse=True)
    g = len(ids)
    flips = rng.choice([-1.0, 1.0], size=(g, boot))[inv]               # n x boot
    ystar = fitted_r[:, None] + flips * resid_r[:, None]
    proj = xtx_inv @ x.T                                                # k x n
    bstar = proj @ ystar                                                # k x boot
    rstar = ystar - x @ bstar
    a = xtx_inv[idx]                                                    # q x k
    scale = g / (g - 1) * (n - 1) / (n - rank)
    s = np.stack([a @ (x[inv == j].T @ rstar[inv == j]) for j in range(g)])   # g x q x boot
    v = scale * np.einsum("gqb,grb->bqr", s, s)                         # boot x q x q
    b = bstar[idx].T                                                    # boot x q
    stats = np.einsum("bq,bq->b", b, np.linalg.solve(v + 1e-14 * np.eye(len(idx)), b[..., None])[..., 0])
    return float((1 + (stats >= observed).sum()) / (1 + boot))


def event_study(df: pd.DataFrame, leads: int = 8, lags: int = 12, boot: int = 0,
                rng: np.random.Generator | None = None) -> dict:
    """Coefficients for each week relative to launch, with week -1 as the reference.

    Weeks further out than the window are binned into the end points. Returns the estimates,
    standard errors and a joint test that all pre-launch coefficients are zero.

    With few states, and fewer still that are treated, the usual clustered Wald test rejects a
    true null far too often (25% instead of 5% in this lab's simulations). With boot > 0 the
    p-value comes from a wild cluster bootstrap instead: the model is refitted with the
    pre-launch effects set to zero, its residuals are flipped in sign state by state at random,
    and the test statistic is recomputed each time (Cameron, Gelbach and Miller, 2008).
    """
    rel = (df["week"] - df["cohort"]).where(df["cohort"] < NEVER)
    rel = rel.clip(-leads, lags)
    ks = [k for k in range(-leads, lags + 1) if k != -1]
    dummies = pd.DataFrame({f"k{k}": (rel == k).astype(float) for k in ks})
    x, names = _design(df, dummies)
    y = df["log_orders"].values
    groups = df["state"].values
    xtx_inv = np.linalg.pinv(x.T @ x)
    rank = np.linalg.matrix_rank(x)
    beta = xtx_inv @ x.T @ y
    v = _cluster_vcov(x, y - x @ beta, groups, xtx_inv, rank)
    est = pd.Series(beta[: len(ks)], index=ks)
    se = pd.Series(np.sqrt(np.diag(v)[: len(ks)]), index=ks)
    pre = [i for i, k in enumerate(ks) if k < -1]
    wald = _wald(beta, v, pre)
    out = {"estimate": est, "se": se, "pretrend_wald": wald, "pretrend_p_naive": float(chi2.sf(wald, len(pre)))}
    if boot:
        rng = rng or np.random.default_rng(0)
        out["pretrend_p"] = _wild_bootstrap_p(x, y, groups, xtx_inv, rank, pre, wald, boot, rng)
    else:
        out["pretrend_p"] = out["pretrend_p_naive"]
    return out


def _wide(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wide = df.pivot_table(index="state", columns="week", values="log_orders")
    cohort = df.groupby("state")["cohort"].first().reindex(wide.index).values
    return wide.values, cohort, wide.columns.values


def _cs_from_means(means: dict, weeks: np.ndarray, sizes: dict, leads: int, lags: int):
    """means maps each cohort (and NEVER) to its mean log orders by week.

    Returns the overall effect, the effect by weeks since launch, and every cohort-week cell.
    """
    never = means[NEVER]
    rels = np.arange(-leads, lags + 1)
    num, den = np.zeros(len(rels)), np.zeros(len(rels))
    post_sum, post_w = 0.0, 0.0
    cells = []
    for g, m in means.items():
        if g == NEVER:
            continue
        base = int(np.searchsorted(weeks, g - 1))
        att = (m - m[base]) - (never - never[base])
        rel = weeks - g
        post = rel >= 0
        post_sum += sizes[g] * att[post].sum()
        post_w += sizes[g] * post.sum()
        inside = (rel >= -leads) & (rel <= lags)
        np.add.at(num, rel[inside] + leads, sizes[g] * att[inside])
        np.add.at(den, rel[inside] + leads, sizes[g])
        cells.append((g, att))
    by_rel = pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=rels)
    return post_sum / post_w, by_rel, cells


def callaway_santanna(df: pd.DataFrame, leads: int = 8, lags: int = 12) -> dict:
    """Group-time effects against never-treated states, aggregated overall and by event time.

    ATT(g, t) = [mean of cohort g at week t minus at week g-1]
              - [mean of never-treated states at week t minus at week g-1]
    The overall effect averages every post-launch cohort-week cell, weighting cohorts by size.
    """
    y, cohort, weeks = _wide(df)
    groups = sorted(set(cohort))
    means = {g: y[cohort == g].mean(axis=0) for g in groups}
    sizes = {g: int((cohort == g).sum()) for g in groups}
    overall, by_rel, cells = _cs_from_means(means, weeks, sizes, leads, lags)
    cells = pd.DataFrame([(g, t, t - g, a, sizes[g]) for g, att in cells for t, a in zip(weeks, att)],
                         columns=["cohort", "week", "rel", "att", "size"])
    return {"overall": overall, "by_rel": by_rel, "cells": cells}


def cs_bootstrap(df: pd.DataFrame, reps: int, rng: np.random.Generator, leads: int = 8, lags: int = 12) -> dict:
    """Standard errors for the Callaway-Sant'Anna estimates by resampling states within cohorts."""
    y, cohort, weeks = _wide(df)
    groups = sorted(set(cohort))
    members = {g: np.where(cohort == g)[0] for g in groups}
    sizes = {g: len(m) for g, m in members.items()}
    overall, rel = [], []
    for _ in range(reps):
        means = {g: y[rng.choice(m, size=len(m), replace=True)].mean(axis=0) for g, m in members.items()}
        o, r, _ = _cs_from_means(means, weeks, sizes, leads, lags)
        overall.append(o)
        rel.append(r)
    rel = pd.DataFrame(rel)
    return {"overall_se": float(np.std(overall, ddof=1)), "by_rel_se": rel.std(ddof=1)}
