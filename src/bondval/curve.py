"""Government (G-sec) yield curve: Nelson-Siegel-Svensson fit per date.

For fixed decay parameters (lam1, lam2) the NSS curve is linear in its four betas, so we
grid-search the decays and solve the betas by least squares for *all dates at once*.
Credit spreads are measured against this curve at each bond's remaining maturity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAM1_GRID = np.geomspace(0.3, 6.0, 14)
LAM2_GRID = np.geomspace(2.0, 20.0, 12)


def nss_loadings(tau: np.ndarray, lam1: float, lam2: float) -> np.ndarray:
    tau = np.maximum(np.asarray(tau, dtype=float), 1e-6)
    x1, x2 = tau / lam1, tau / lam2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return np.stack([np.ones_like(tau), f1, f2, f3], axis=-1)


class YieldCurves:
    """Daily NSS curves. ``yield_at(dates, tau)`` evaluates the curve of each date."""

    def __init__(self, gov: pd.DataFrame):
        required = {"date", "tenor_years", "yield"}
        missing = required - set(gov.columns)
        if missing:
            raise ValueError(f"gov curve missing columns: {sorted(missing)}")
        wide = gov.pivot_table(index="date", columns="tenor_years", values="yield", aggfunc="mean").sort_index()
        if wide.shape[1] < 4:
            raise ValueError("need at least 4 tenors to fit a Nelson-Siegel-Svensson curve")
        self.dates = pd.to_datetime(wide.index).values.astype("datetime64[D]").astype(np.int64)
        tenors = wide.columns.to_numpy(dtype=float)
        Y = wide.to_numpy(dtype=float)
        self.params = np.empty((len(self.dates), 6))
        best_sse = np.full(len(self.dates), np.inf)
        complete = ~np.isnan(Y).any(axis=1)
        for lam1 in LAM1_GRID:
            for lam2 in LAM2_GRID:
                if lam2 <= lam1:
                    continue
                X = nss_loadings(tenors, lam1, lam2)
                if complete.any():
                    beta, *_ = np.linalg.lstsq(X, Y[complete].T, rcond=None)
                    sse = ((X @ beta - Y[complete].T) ** 2).sum(axis=0)
                    rows = np.flatnonzero(complete)
                    better = sse < best_sse[rows]
                    upd = rows[better]
                    best_sse[upd] = sse[better]
                    self.params[upd, :4] = beta[:, better].T
                    self.params[upd, 4] = lam1
                    self.params[upd, 5] = lam2
                for r in np.flatnonzero(~complete):  # dates with missing tenors
                    ok = ~np.isnan(Y[r])
                    if ok.sum() < 4:
                        continue
                    b, *_ = np.linalg.lstsq(X[ok], Y[r, ok], rcond=None)
                    sse_r = float(((X[ok] @ b - Y[r, ok]) ** 2).sum())
                    if sse_r < best_sse[r]:
                        best_sse[r] = sse_r
                        self.params[r] = [*b, lam1, lam2]
        valid = np.isfinite(best_sse)
        self.dates, self.params = self.dates[valid], self.params[valid]
        self.rmse = np.sqrt(best_sse[valid] / np.maximum((~np.isnan(Y[valid])).sum(axis=1), 1))

    def _row(self, days: np.ndarray) -> np.ndarray:
        """Index of the latest curve on or before each day (no look-ahead)."""
        idx = np.searchsorted(self.dates, days, side="right") - 1
        if (idx < 0).any():
            raise ValueError("valuation date precedes the first available government curve")
        return idx

    def yield_at(self, days, tau) -> np.ndarray:
        days = np.asarray(days, dtype=np.int64)
        tau = np.maximum(np.asarray(tau, dtype=float), 1e-6)
        p = self.params[self._row(days)]
        lam1, lam2 = p[:, 4], p[:, 5]
        x1, x2 = tau / lam1, tau / lam2
        f1 = (1 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
        return p[:, 0] + p[:, 1] * f1 + p[:, 2] * f2 + p[:, 3] * f3
