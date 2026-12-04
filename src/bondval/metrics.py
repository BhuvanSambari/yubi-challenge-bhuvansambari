"""Evaluation metrics for point estimates and confidence ranges (units: basis points)."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def point_metrics(y, y_hat) -> dict:
    e = np.asarray(y_hat) - np.asarray(y)
    return {
        "n": int(len(e)),
        "mae_bps": float(np.mean(np.abs(e))),
        "rmse_bps": float(np.sqrt(np.mean(e**2))),
        "median_ae_bps": float(np.median(np.abs(e))),
        "bias_bps": float(np.mean(e)),
    }


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler / Gneiting-Raftery interval score: width + 2/alpha * miss distance. Lower is better."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    width = hi - lo
    below = (2 / alpha) * (lo - y) * (y < lo)
    above = (2 / alpha) * (y - hi) * (y > hi)
    return float(np.mean(width + below + above))


def pinball(y, q, tau: float) -> float:
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def crps_from_quantiles(y, quantiles: dict[float, np.ndarray]) -> float:
    """CRPS approximated as 2 x mean pinball loss over an even quantile grid."""
    return float(2 * np.mean([pinball(y, q, t) for t, q in quantiles.items()]))


def interval_metrics(y, y_hat, lo, hi, levels) -> dict:
    """lo/hi are (n, L) arrays aligned with ``levels``."""
    out = {}
    abs_err = np.abs(np.asarray(y_hat) - np.asarray(y))
    for j, lev in enumerate(levels):
        key = f"{int(round(lev * 100))}"
        out[f"coverage_{key}"] = coverage(y, lo[:, j], hi[:, j])
        out[f"width_{key}_bps"] = float(np.mean(hi[:, j] - lo[:, j]))
        out[f"interval_score_{key}"] = interval_score(y, lo[:, j], hi[:, j], 1 - lev)
    j90 = list(levels).index(0.9) if 0.9 in levels else len(levels) // 2
    w90 = hi[:, j90] - lo[:, j90]
    # undefined (not an error) when widths or errors are constant, e.g. an unnormalised baseline
    defined = len(y) > 2 and np.ptp(w90) > 0 and np.ptp(abs_err) > 0
    rho = spearmanr(w90, abs_err).statistic if defined else np.nan
    out["width_error_spearman"] = float(rho)
    out["nesting_violations"] = int(((np.diff(lo, axis=1) > 1e-9) | (np.diff(hi, axis=1) < -1e-9)).sum())
    out["point_outside_range"] = int(((y_hat < lo[:, 0] - 1e-9) | (y_hat > hi[:, 0] + 1e-9)).sum())
    return out
