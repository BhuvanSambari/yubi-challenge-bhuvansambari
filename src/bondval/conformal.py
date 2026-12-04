"""Distribution-free confidence ranges.

Score: z = (y - y_hat) / sigma_hat   (signed, normalised by a learned difficulty scale)

* **Asymmetric**: lower and upper tails use their own empirical quantiles (spreads blow out
  more often than they collapse).
* **Mondrian**: quantiles are computed separately per liquidity group, so coverage holds
  within each group, not only on average. Groups smaller than ``min_group`` are pooled.
* **Finite-sample correction**: the k-th order statistic with k = ceil((n + 1)(1 - a/2)) gives
  P(y >= lower and y <= upper) >= 1 - a under exchangeability (split conformal).
* **Nested by construction**: every level is read off the same score distribution, and a
  final monotone pass guarantees 80% ⊂ 90% ⊂ 95% ⊂ 99% even when a level falls back to the
  pooled distribution.
* **Adaptive (ACI, Gibbs & Candes 2021)**: in streaming use, the miscoverage target of each
  level is nudged after every observed outcome, and new scores join a rolling pool. This
  restores coverage after regime shifts at the cost of temporarily wider ranges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


def conformal_lower_upper(scores_sorted: np.ndarray, alpha: float) -> tuple[float, float]:
    """Finite-sample split-conformal tail quantiles for miscoverage ``alpha``.

    Returns (-inf, +inf) components when n is too small for the requested level.
    """
    n = len(scores_sorted)
    k_hi = int(np.ceil((n + 1) * (1 - alpha / 2)))
    k_lo = int(np.floor((n + 1) * (alpha / 2)))
    hi = scores_sorted[k_hi - 1] if 1 <= k_hi <= n else np.inf
    lo = scores_sorted[k_lo - 1] if 1 <= k_lo <= n else -np.inf
    return float(lo), float(hi)


@dataclass
class MondrianConformal:
    min_group: int = 80

    def fit(self, scores: np.ndarray, groups: np.ndarray) -> MondrianConformal:
        scores = np.asarray(scores, dtype=float)
        groups = np.asarray(groups)
        keep = np.isfinite(scores)
        scores, groups = scores[keep], groups[keep]
        if len(scores) < 20:
            raise ValueError("need at least 20 calibration points")
        self.pooled = np.sort(scores)
        self.by_group: dict[int, np.ndarray] = {}
        uniq = sorted(np.unique(groups))
        # pool small groups into their nearest neighbour on the liquidity ordering
        mapping = {}
        for g in uniq:
            mapping[g] = g
        for g in uniq:
            if (groups == g).sum() < self.min_group:
                neighbours = [h for h in uniq if h != g and (groups == h).sum() >= self.min_group]
                mapping[g] = min(neighbours, key=lambda h: abs(h - g)) if neighbours else None
        self.mapping = mapping
        for g in uniq:
            target = mapping[g]
            if target is not None and target == g:
                self.by_group[g] = np.sort(scores[groups == g])
        for g in uniq:  # merged groups share their neighbour's scores plus their own
            target = mapping[g]
            if target is not None and target != g:
                self.by_group[g] = np.sort(np.concatenate([self.by_group[target], scores[groups == g]]))
        return self

    def _scores_for(self, g) -> np.ndarray:
        s = self.by_group.get(g)
        return self.pooled if s is None else s

    def tail_quantiles(self, groups: np.ndarray, levels=LEVELS) -> tuple[np.ndarray, np.ndarray]:
        """(n, L) arrays of lower/upper score quantiles, nested across levels."""
        groups = np.asarray(groups)
        levels = np.asarray(levels, dtype=float)
        order = np.argsort(levels)
        lo = np.empty((len(groups), len(levels)))
        hi = np.empty((len(groups), len(levels)))
        for g in np.unique(groups):
            m = groups == g
            s = self._scores_for(g)
            for j, lev in enumerate(levels):
                a = 1 - lev
                ql, qh = conformal_lower_upper(s, a)
                if not np.isfinite(ql) or not np.isfinite(qh):  # group too small for this level
                    ql, qh = conformal_lower_upper(self.pooled, a)
                    if not np.isfinite(ql):
                        ql = self.pooled[0] - (self.pooled[-1] - self.pooled[0])
                    if not np.isfinite(qh):
                        qh = self.pooled[-1] + (self.pooled[-1] - self.pooled[0])
                lo[m, j], hi[m, j] = ql, qh
        # enforce nesting: wider levels can only extend the range
        lo[:, order] = np.minimum.accumulate(lo[:, order], axis=1)
        hi[:, order] = np.maximum.accumulate(hi[:, order], axis=1)
        return lo, hi

    def quantile(self, groups: np.ndarray, tau: float) -> np.ndarray:
        """Plain empirical quantile of the score distribution (for pinball / CRPS)."""
        groups = np.asarray(groups)
        out = np.empty(len(groups))
        for g in np.unique(groups):
            out[groups == g] = np.quantile(self._scores_for(g), tau)
        return out


def intervals(y_hat, sigma, lo_q, hi_q):
    """Turn score quantiles into (n, L) lower/upper bounds."""
    y_hat = np.asarray(y_hat)[:, None]
    sigma = np.asarray(sigma)[:, None]
    return y_hat + lo_q * sigma, y_hat + hi_q * sigma


@dataclass
class AdaptiveConformal:
    """ACI on top of a rolling score pool, processed day by day in time order."""

    gamma: float = 0.005
    window: int = 3000
    levels: tuple = LEVELS

    def run(self, days, y, y_hat, sigma, groups, calib_scores, calib_groups, min_group: int = 80):
        days = np.asarray(days)
        y, y_hat, sigma, groups = map(np.asarray, (y, y_hat, sigma, groups))
        order = np.argsort(days, kind="mergesort")
        alpha_t = np.array([1 - lev for lev in self.levels])
        target = alpha_t.copy()
        pool_s = list(np.asarray(calib_scores)[-self.window :])
        pool_g = list(np.asarray(calib_groups)[-self.window :])
        lo = np.empty((len(y), len(self.levels)))
        hi = np.empty((len(y), len(self.levels)))
        alpha_hist = []
        uniq_days = np.unique(days[order])
        for d in uniq_days:
            idx = order[days[order] == d]
            mc = MondrianConformal(min_group=min_group).fit(np.array(pool_s), np.array(pool_g))
            eff_levels = 1 - np.clip(alpha_t, 1e-4, 0.9)
            lq, hq = mc.tail_quantiles(groups[idx], eff_levels)
            # keep nesting in the *nominal* level order
            lq = np.minimum.accumulate(lq, axis=1)
            hq = np.maximum.accumulate(hq, axis=1)
            lo[idx], hi[idx] = intervals(y_hat[idx], sigma[idx], lq, hq)
            miss = (y[idx, None] < lo[idx]) | (y[idx, None] > hi[idx])
            alpha_t = alpha_t + self.gamma * (target * len(idx) - miss.sum(axis=0))
            alpha_hist.append((d, *alpha_t))
            new_scores = (y[idx] - y_hat[idx]) / sigma[idx]
            pool_s.extend(new_scores.tolist())
            pool_g.extend(groups[idx].tolist())
            pool_s, pool_g = pool_s[-self.window :], pool_g[-self.window :]
        return lo, hi, np.array(alpha_hist)
