"""Statistics that respect cross-sectional dependence.

Errors on the same day share market moves, so they are not independent: a binomial or
i.i.d. bootstrap interval would be too narrow. We resample *whole days* (block bootstrap)
and compare forecasts with the Diebold-Mariano test on daily mean losses (Newey-West HAC).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def day_bootstrap_ci(values, days, stat=np.mean, n_boot: int = 1000, seed: int = 0, ci: float = 0.95):
    values, days = np.asarray(values, dtype=float), np.asarray(days)
    uniq, inv = np.unique(days, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    if stat is np.mean:
        boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    else:  # generic statistic: rebuild the sample
        groups = [values[inv == k] for k in range(len(uniq))]
        boot = np.array([stat(np.concatenate([groups[k] for k in d])) for d in draws])
    a = (1 - ci) / 2
    return float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def diebold_mariano(loss_a, loss_b, days) -> dict:
    """H0: equal expected loss. Negative statistic => model A has lower loss."""
    loss_a, loss_b, days = np.asarray(loss_a), np.asarray(loss_b), np.asarray(days)
    uniq, inv = np.unique(days, return_inverse=True)
    d = np.bincount(inv, weights=loss_a - loss_b) / np.bincount(inv)
    T = len(d)
    if T < 10:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "days": T}
    dc = d - d.mean()
    lag = int(np.floor(T ** (1 / 3)))
    lrv = dc @ dc / T
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * (dc[k:] @ dc[:-k]) / T
    stat = d.mean() / np.sqrt(max(lrv, 1e-18) / T)
    return {"dm_stat": float(stat), "p_value": float(2 * norm.sf(abs(stat))), "days": T, "mean_diff": float(d.mean())}
