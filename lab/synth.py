"""Synthetic control for geo experiments.

When a campaign runs in a handful of cities, there is no randomised control group. Synthetic
control builds one: a weighted blend of untreated cities whose sales tracked the treated
cities closely before the campaign. After launch, the blend shows what the treated cities
would most likely have sold without the campaign.

Each city's daily sales are first divided by its own pre-period average, so cities of very
different sizes can be blended. Weights are non-negative and sum to one, which keeps the
synthetic series an interpolation of real cities rather than an extrapolation.

Inference uses placebo groups: the same method is run many times on random groups of
untreated cities, where the true effect is zero. Their estimated "lifts" show how large an
effect noise alone produces, which gives a p-value and an interval for the real estimate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


def fit_weights(donors_pre: np.ndarray, target_pre: np.ndarray, penalty: float = 1e4) -> np.ndarray:
    """Non-negative weights summing to one that best reproduce target_pre from donors_pre.

    The sum-to-one constraint is added as an extra, heavily weighted row of the least squares
    problem, which non-negative least squares then satisfies almost exactly.
    """
    t0, j = donors_pre.shape
    a = np.vstack([donors_pre, penalty * np.ones((1, j))])
    b = np.concatenate([target_pre, [penalty]])
    w, _ = nnls(a, b, maxiter=50 * j)
    return w / w.sum()


@dataclass
class SynthFit:
    weights: np.ndarray
    actual: np.ndarray          # target sales (original units)
    synthetic: np.ndarray       # counterfactual sales (original units)
    pre: np.ndarray             # boolean mask of pre-period days
    post: np.ndarray            # boolean mask of test days

    @property
    def lift(self) -> float:
        return float(self.actual[self.post].sum() / self.synthetic[self.post].sum() - 1)

    @property
    def incremental(self) -> float:
        return float((self.actual - self.synthetic)[self.post].sum())

    @property
    def pre_fit_error(self) -> float:
        """Mean absolute percentage error of the synthetic series before launch."""
        a, s = self.actual[self.pre], self.synthetic[self.pre]
        return float(np.mean(np.abs(a - s) / a))


def synth(target: np.ndarray, donors: np.ndarray, pre: np.ndarray, post: np.ndarray) -> SynthFit:
    """target: daily sales of the treated group (T,). donors: daily sales of untreated cities (T, J)."""
    t_scale = target[pre].mean()
    d_scale = donors[pre].mean(axis=0)
    w = fit_weights(donors[pre] / d_scale, target[pre] / t_scale)
    synthetic = (donors / d_scale) @ w * t_scale
    return SynthFit(w, target, synthetic, pre, post)


def placebo_lifts(donors: np.ndarray, pre: np.ndarray, post: np.ndarray, group_size: int,
                  n_groups: int, rng: np.random.Generator) -> np.ndarray:
    """Estimated lifts for random groups of untreated cities, where the truth is zero."""
    j = donors.shape[1]
    out = np.empty(n_groups)
    for g in range(n_groups):
        idx = rng.choice(j, size=group_size, replace=False)
        rest = np.setdiff1d(np.arange(j), idx)
        out[g] = synth(donors[:, idx].sum(axis=1), donors[:, rest], pre, post).lift
    return out


def placebo_inference(estimate: float, placebos: np.ndarray, level: float = 0.90) -> dict:
    """Two-sided p-value and interval from the placebo distribution of estimation error."""
    p = (1 + np.sum(np.abs(placebos) >= abs(estimate))) / (1 + placebos.size)
    lo, hi = np.quantile(placebos, [(1 - level) / 2, (1 + level) / 2])
    return {"p_value": float(p), "interval": [float(estimate - hi), float(estimate - lo)]}
