import numpy as np
import pytest

from bondval.metrics import (
    coverage,
    crps_from_quantiles,
    interval_metrics,
    interval_score,
    pinball,
    point_metrics,
)
from bondval.stats import day_bootstrap_ci, diebold_mariano


def test_interval_score_hand_computed():
    # width 2; y=4 above upper 1 by 3 -> penalty 2/0.1*3 = 60
    assert interval_score([0.0, 4.0], [-1, -1], [1, 1], 0.1) == pytest.approx((2 + (2 + 60)) / 2)


def test_pinball_and_coverage():
    assert pinball([1.0], [0.0], 0.9) == pytest.approx(0.9)
    assert pinball([-1.0], [0.0], 0.9) == pytest.approx(0.1)
    assert coverage([0, 1, 2, 3], 0.5, 2.5) == 0.5


def test_crps_of_perfect_point_forecast_is_zero():
    y = np.array([1.0, 2.0])
    assert crps_from_quantiles(y, {t: y for t in (0.1, 0.5, 0.9)}) == 0.0


def test_point_and_interval_metrics_shapes():
    y = np.array([0.0, 1.0, 2.0])
    lo = np.array([[-1, -2], [0, -1], [1, 0]], dtype=float)
    hi = lo + np.array([2, 4])
    m = interval_metrics(y, y, lo, hi, (0.8, 0.9))
    assert m["coverage_80"] == 1.0 and m["nesting_violations"] == 0 and m["point_outside_range"] == 0
    assert point_metrics(y, y + 1)["bias_bps"] == 1.0


def test_day_bootstrap_ci_contains_mean_and_is_reproducible():
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(60), 20)
    v = rng.normal(5, 1, len(days)) + np.repeat(rng.normal(0, 1, 60), 20)  # day-level shocks
    a = day_bootstrap_ci(v, days, seed=1)
    assert a == day_bootstrap_ci(v, days, seed=1)
    assert a[0] < v.mean() < a[1]
    # day-clustered CI must be wider than a naive i.i.d. one
    naive = 1.96 * v.std() / np.sqrt(len(v))
    assert (a[1] - a[0]) / 2 > naive


def test_diebold_mariano_detects_better_forecast():
    rng = np.random.default_rng(2)
    days = np.repeat(np.arange(100), 10)
    la = np.abs(rng.normal(0, 1, 1000))
    lb = np.abs(rng.normal(0, 1.5, 1000))
    res = diebold_mariano(la, lb, days)
    assert res["dm_stat"] < 0 and res["p_value"] < 0.01
    same = diebold_mariano(la, la + rng.normal(0, 1e-3, 1000), days)
    assert same["p_value"] > 0.01
