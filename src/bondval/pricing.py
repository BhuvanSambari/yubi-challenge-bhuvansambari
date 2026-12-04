"""Vectorised fixed-income maths: accrued interest, price <-> yield, duration.

Yield convention (Indian corporate bonds, XIRR style):
    dirty = sum_k CF_k * (1 + y) ** (-(d_k - s) / 365),   over due dates d_k > s
    clean = dirty - accrued
Annual compounding, Actual/365 time to each scheduled (unadjusted) due date.

Cash flows of many bonds are stored in padded (n_bonds, max_flows) arrays so that thousands
of (bond, date, yield) queries are priced in one NumPy pass with no Python loop per bond.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bondval.conventions import bond_cashflows

EPOCH = date(1970, 1, 1)
_FAR = np.iinfo(np.int64).max // 4


def to_days(values) -> np.ndarray:
    """Dates (scalars, sequences, Series) -> int64 days since 1970-01-01."""
    arr = pd.to_datetime(pd.Series(values) if not np.isscalar(values) else [values])
    return arr.values.astype("datetime64[D]").astype(np.int64)


@dataclass
class CashflowTable:
    """Padded cash-flow arrays for a universe of bonds (row i == bond i)."""

    isins: np.ndarray
    due: np.ndarray  # (B, K) int days, padded with a far-future sentinel
    start: np.ndarray  # (B, K) period start day of each flow
    coupon: np.ndarray  # (B, K) coupon amount
    amount: np.ndarray  # (B, K) coupon + principal
    maturity: np.ndarray  # (B,) int days
    issue: np.ndarray  # (B,) int days

    @classmethod
    def from_bonds(cls, bonds: pd.DataFrame) -> CashflowTable:
        flows = []
        for row in bonds.itertuples(index=False):
            flows.append(
                bond_cashflows(
                    float(row.coupon),
                    pd.Timestamp(row.issue_date).date(),
                    pd.Timestamp(row.maturity_date).date(),
                    int(row.frequency),
                )
            )
        n, k = len(flows), max(len(f) for f in flows)
        due = np.full((n, k), _FAR, dtype=np.int64)
        start = np.full((n, k), _FAR, dtype=np.int64)
        coupon = np.zeros((n, k))
        amount = np.zeros((n, k))
        for i, fl in enumerate(flows):
            for j, cf in enumerate(fl):
                due[i, j] = (cf.due_date - EPOCH).days
                start[i, j] = (cf.period_start - EPOCH).days
                coupon[i, j] = cf.coupon
                amount[i, j] = cf.amount
        return cls(
            isins=bonds["isin"].to_numpy(),
            due=due,
            start=start,
            coupon=coupon,
            amount=amount,
            maturity=to_days(bonds["maturity_date"]),
            issue=to_days(bonds["issue_date"]),
        )

    def index_of(self, isins) -> np.ndarray:
        lookup = pd.Index(self.isins)
        idx = lookup.get_indexer(pd.Series(isins))
        if (idx < 0).any():
            raise KeyError("unknown ISIN in query")
        return idx

    # ---- core maths ---------------------------------------------------------------
    def _future(self, b: np.ndarray, s: np.ndarray):
        due = self.due[b]
        live = due > s[:, None]
        tau = np.where(live, (due - s[:, None]) / 365.0, 0.0)
        amt = np.where(live, self.amount[b], 0.0)
        return tau, amt

    def accrued(self, b: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Accrued interest: pro-rata share of the current period's coupon."""
        b = np.asarray(b)
        s = np.asarray(s, dtype=np.int64)
        start, due = self.start[b], self.due[b]
        in_period = (start <= s[:, None]) & (s[:, None] < due)
        length = np.where(in_period, due - start, 1)
        frac = np.where(in_period, (s[:, None] - start) / length, 0.0)
        return (frac * self.coupon[b]).sum(axis=1)

    def dirty_price(self, b, s, y) -> np.ndarray:
        b = np.asarray(b)
        s = np.asarray(s, dtype=np.int64)
        y = np.asarray(y, dtype=float)
        tau, amt = self._future(b, s)
        return (amt * (1.0 + y[:, None]) ** (-tau)).sum(axis=1)

    def clean_price(self, b, s, y) -> np.ndarray:
        return self.dirty_price(b, s, y) - self.accrued(b, s)

    def dirty_dprice_dy(self, b, s, y) -> np.ndarray:
        b = np.asarray(b)
        s = np.asarray(s, dtype=np.int64)
        y = np.asarray(y, dtype=float)
        tau, amt = self._future(b, s)
        return (-tau * amt * (1.0 + y[:, None]) ** (-tau - 1.0)).sum(axis=1)

    def modified_duration(self, b, s, y) -> np.ndarray:
        return -self.dirty_dprice_dy(b, s, y) / self.dirty_price(b, s, y)

    def yield_from_clean(self, b, s, clean, tol: float = 1e-12, max_iter: int = 60, on_fail: str = "raise") -> np.ndarray:
        """Invert clean price -> yield. Vectorised Newton, Brent fallback; never returns NaN
        for a price that has a solution in [-50%, 500%]. ``on_fail="nan"`` marks impossible
        prices (e.g. fat-finger prints) as NaN instead of raising."""
        b = np.asarray(b)
        s = np.asarray(s, dtype=np.int64)
        target = np.asarray(clean, dtype=float) + self.accrued(b, s)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._solve(b, s, target, tol, max_iter, on_fail)

    def _solve(self, b, s, target, tol, max_iter, on_fail) -> np.ndarray:
        # Each row iterates independently and is frozen once converged, so a row's result never
        # depends on which other rows share the batch (bit-for-bit reproducibility).
        y = np.full(target.shape, 0.08)
        done = np.zeros(target.shape, dtype=bool)
        for _ in range(max_iter):
            act = np.flatnonzero(~done)
            if len(act) == 0:
                break
            p = self.dirty_price(b[act], s[act], y[act])
            dp = self.dirty_dprice_dy(b[act], s[act], y[act])
            step = np.where(dp != 0, (p - target[act]) / np.where(dp == 0, 1, dp), 0.0)
            y_new = y[act] - step
            bad = ~np.isfinite(y_new) | (y_new <= -0.99)
            y[act] = np.where(bad, y[act], y_new)
            done[act] = (np.abs(step) < tol) & ~bad
        resid = np.abs(self.dirty_price(b, s, y) - target)
        need = ~done | ~np.isfinite(y) | (resid > 1e-8)
        for i in np.flatnonzero(need):
            f = lambda yy, i=i: self.dirty_price(b[i : i + 1], s[i : i + 1], np.array([yy]))[0] - target[i]  # noqa: E731
            try:
                y[i] = brentq(f, -0.5, 5.0, xtol=1e-14, maxiter=200)
            except ValueError as exc:  # no root in bracket: price outside any sane yield
                if on_fail == "nan":
                    y[i] = np.nan
                    continue
                raise ValueError(f"price {target[i]:.4f} has no yield in [-50%, 500%]") from exc
        return y
