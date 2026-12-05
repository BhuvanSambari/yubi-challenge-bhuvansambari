"""Joint state-space filter across bonds: rating-group factor + issuer premium + bond basis.

The per-bond Kalman filter (features.py) only learns from a bond's own prints. Illiquid bonds rarely
print, but their issuer's other bonds and their rating group do. This filter shares that information:

    r = spread - f(rating, tenor)            (residual over the frozen spread matrix)
    r = a_g(t) + u_I(t) + v_j(t) + e,        e ~ N(0, c0^2 + c1^2 / size_cr)

    a_g  random walk per rating bucket       (market repricing of a whole bucket)
    u_I  Ornstein-Uhlenbeck issuer premium   (mean-reverts to the matrix level)
    v_j  Ornstein-Uhlenbeck bond basis       (faster mean reversion)

As a bond goes without prints, its own basis decays toward zero and its variance grows to the
stationary level, while bucket and issuer moves keep flowing in from other bonds' prints. States are
treated as independent Gaussians after each update (cross-covariances dropped), which keeps the
filter O(prints) and errs toward wider variances.

Prints are processed in information-arrival order (``avail``). A query for day d reads each state as
it stood after the last update strictly before d, then propagates it to d: no look-ahead.
Hyper-parameters maximise the Gaussian likelihood of one-step innovations of training prints only,
on a small grid scaled to the training residual spread. Output feeds the LightGBM models as two
features (filtered value minus anchor, filtered standard deviation); chosen on development worlds
(MAE 12.94 -> 11.95 bp, better in 8/8), see docs/DECISIONS.md.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR = 365.0
GRID_FACTOR_VOL = (5.0, 15.0, 40.0)  # bp per sqrt(year)
GRID_ISSUER_SD = (0.3, 0.6)  # x training residual sd
GRID_ISSUER_HL = (0.5, 2.0)  # years
GRID_BOND_SD = (0.2, 0.5)  # x training residual sd
GRID_BOND_HL = (0.25, 1.0)  # years
GRID_NOISE_C0 = (3.0, 8.0)  # bp
NOISE_C1 = 5.0  # bp * sqrt(crore)
CLIP_SD = 3.5  # innovation clip: one wild print moves states a bounded amount
PRIOR_FACTOR_VAR = 25.0
MIN_TRAIN = 50


def _run(day, g, iu, iv, x, size, n_g, n_u, n_v, hp, record=False):
    """One pass. Returns (sum of training log-likelihood terms, history) for rows sorted by day."""
    qa, sdu, hlu, sdv, hlv, c0 = hp
    qa2, su2, sv2 = qa * qa / YEAR, sdu * sdu, sdv * sdv
    ku, kv = math.log(2) / (hlu * YEAR), math.log(2) / (hlv * YEAR)
    a, pa, ta = [0.0] * n_g, [PRIOR_FACTOR_VAR] * n_g, [None] * n_g
    um, uv, ut = [0.0] * n_u, [su2] * n_u, [None] * n_u
    vm, vv, vt = [0.0] * n_v, [sv2] * n_v, [None] * n_v
    rec_g, rec_u, rec_v = [], [], []
    ll = 0.0
    n = len(day)
    s = 0
    while s < n:
        t = day[s]
        e = s
        while e < n and day[e] == t:
            e += 1
        for k in range(s, e):  # advance the buckets touched today
            gk = g[k]
            if ta[gk] is not None and ta[gk] != t:
                pa[gk] += qa2 * (t - ta[gk])
            ta[gk] = t
        for k in range(s, e):  # predict, score, update (sequentially within the day)
            gk, uk, vk = g[k], iu[k], iv[k]
            if ut[uk] is not None and ut[uk] != t:
                phi = math.exp(-ku * (t - ut[uk]))
                um[uk] *= phi
                uv[uk] = phi * phi * uv[uk] + su2 * (1 - phi * phi)
            if vt[vk] is not None and vt[vk] != t:
                phi = math.exp(-kv * (t - vt[vk]))
                vm[vk] *= phi
                vv[vk] = phi * phi * vv[vk] + sv2 * (1 - phi * phi)
            ut[uk] = vt[vk] = t
            r = c0 * c0 + NOISE_C1 * NOISE_C1 / max(size[k], 0.05)
            S = pa[gk] + uv[uk] + vv[vk] + r
            nu = x[k] - (a[gk] + um[uk] + vm[vk])
            ll -= 0.5 * (math.log(S) + nu * nu / S)
            lim = CLIP_SD * math.sqrt(S)
            nu = lim if nu > lim else (-lim if nu < -lim else nu)
            a[gk] += pa[gk] / S * nu
            pa[gk] -= pa[gk] * pa[gk] / S
            um[uk] += uv[uk] / S * nu
            uv[uk] -= uv[uk] * uv[uk] / S
            vm[vk] += vv[vk] / S * nu
            vv[vk] -= vv[vk] * vv[vk] / S
            if record:
                rec_u.append((t, uk, um[uk], uv[uk]))
                rec_v.append((t, vk, vm[vk], vv[vk]))
        if record:
            for gk in set(g[s:e]):
                rec_g.append((t, gk, a[gk], pa[gk]))
        s = e
    return ll, (rec_g, rec_u, rec_v)


@dataclass
class JointFilter:
    hp: tuple
    groups: pd.DataFrame
    issuers: pd.DataFrame
    bonds: pd.DataFrame
    issuer_codes: pd.Index
    bond_codes: pd.Index

    @classmethod
    def fit(cls, avail, bucket, issuer, isin, resid, size, fit_end: int) -> JointFilter:
        order = np.argsort(np.asarray(avail, dtype=np.int64), kind="mergesort")
        day = np.asarray(avail, dtype=np.int64)[order]
        g = np.asarray(bucket, dtype=np.int64)[order]
        iu, icodes = pd.factorize(np.asarray(issuer)[order])
        iv, vcodes = pd.factorize(np.asarray(isin)[order])
        x = np.asarray(resid, dtype=float)[order]
        sz = np.asarray(size, dtype=float)[order]
        n_g = int(g.max()) + 1 if len(g) else 1
        lists = [day.tolist(), g.tolist(), iu.tolist(), iv.tolist(), x.tolist(), sz.tolist()]
        train = day < fit_end
        sd0 = float(np.std(x[train])) if train.sum() >= MIN_TRAIN else 50.0
        grid = list(itertools.product(GRID_FACTOR_VOL, [k * sd0 for k in GRID_ISSUER_SD], GRID_ISSUER_HL,
                                      [k * sd0 for k in GRID_BOND_SD], GRID_BOND_HL, GRID_NOISE_C0))
        if train.sum() >= MIN_TRAIN:
            m = int(train.sum())  # training rows are a prefix (sorted by availability)
            tl = [col[:m] for col in lists]
            best = max(grid, key=lambda hp: _run(*tl, n_g, len(icodes), len(vcodes), hp)[0])
        else:
            best = (GRID_FACTOR_VOL[1], 0.3 * sd0, GRID_ISSUER_HL[1], 0.2 * sd0, GRID_BOND_HL[1], GRID_NOISE_C0[1])
        _, (rg, ru, rv) = _run(*lists, n_g, len(icodes), len(vcodes), best, record=True)
        cols = ["t", "k", "m", "v"]
        return cls(best, pd.DataFrame(rg, columns=cols), pd.DataFrame(ru, columns=cols),
                   pd.DataFrame(rv, columns=cols), pd.Index(icodes), pd.Index(vcodes))

    @staticmethod
    def _asof(hist: pd.DataFrame, keys: np.ndarray, days: np.ndarray):
        """State (m, v, t) after the last update strictly before each day; NaN if none."""
        q = pd.DataFrame({"k": keys, "t": days, "qid": np.arange(len(days))}).sort_values("t", kind="mergesort")
        if hist.empty:
            return np.full(len(days), np.nan), np.full(len(days), np.nan), np.full(len(days), np.nan)
        h = hist.rename(columns={"t": "th"}).sort_values("th", kind="mergesort")
        m = pd.merge_asof(q, h, left_on="t", right_on="th", by="k", allow_exact_matches=False,
                          direction="backward").sort_values("qid")
        return m["m"].to_numpy(float), m["v"].to_numpy(float), m["th"].to_numpy(float)

    def query(self, bucket, issuer, isin, days):
        """Filtered residual mean and variance for (bond, day) queries, from information before `day`."""
        qa, sdu, hlu, sdv, hlv, _ = self.hp
        days = np.asarray(days, dtype=np.int64)
        g = np.asarray(bucket, dtype=np.int64)
        iu = self.issuer_codes.get_indexer(np.asarray(issuer))
        iv = self.bond_codes.get_indexer(np.asarray(isin))
        am, av, at = self._asof(self.groups, g, days)
        um, uv, ut = self._asof(self.issuers, iu, days)
        vm, vv, vt = self._asof(self.bonds, iv, days)
        av = np.where(np.isnan(am), PRIOR_FACTOR_VAR, av + qa * qa / YEAR * (days - np.nan_to_num(at)))
        am = np.nan_to_num(am)
        pu = np.exp(-math.log(2) / (hlu * YEAR) * (days - np.nan_to_num(ut)))
        pv = np.exp(-math.log(2) / (hlv * YEAR) * (days - np.nan_to_num(vt)))
        um2 = np.where(np.isnan(um), 0.0, um * pu)
        uv2 = np.where(np.isnan(um), sdu * sdu, uv * pu * pu + sdu * sdu * (1 - pu * pu))
        vm2 = np.where(np.isnan(vm), 0.0, vm * pv)
        vv2 = np.where(np.isnan(vm), sdv * sdv, vv * pv * pv + sdv * sdv * (1 - pv * pv))
        return am + um2 + vm2, av + uv2 + vv2
