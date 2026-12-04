import numpy as np
import pandas as pd
import pytest

from bondval.curve import YieldCurves, nss_loadings


def _gov(params, tenors, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d, (b0, b1, b2, b3, l1, l2) in zip(pd.bdate_range("2024-01-01", periods=len(params)), params, strict=True):
        y = nss_loadings(np.array(tenors), l1, l2) @ np.array([b0, b1, b2, b3])
        y = y + rng.normal(0, noise, len(tenors))
        rows += [{"date": d, "tenor_years": t, "yield": v} for t, v in zip(tenors, y, strict=True)]
    return pd.DataFrame(rows)


TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30]


def test_fit_reproduces_curve_within_half_basis_point():
    params = [(0.072, -0.010, 0.006, 0.004, 1.5, 8.0), (0.070, -0.004, -0.010, 0.010, 0.9, 12.0)]
    curves = YieldCurves(_gov(params, TENORS))
    days = curves.dates
    for row, p in enumerate(params):
        for tau in [0.4, 1.7, 4.2, 9.0, 25.0]:
            truth = nss_loadings(np.array([tau]), p[4], p[5]) @ np.array(p[:4])
            got = curves.yield_at(days[row : row + 1], [tau])[0]
            assert abs(got - truth[0]) < 5e-5


def test_curve_lookup_uses_latest_date_on_or_before_no_lookahead():
    params = [(0.07, -0.01, 0, 0, 1.5, 8.0), (0.09, -0.01, 0, 0, 1.5, 8.0)]
    curves = YieldCurves(_gov(params, TENORS))
    d0, d1 = curves.dates
    assert curves.yield_at([d0], [10])[0] == pytest.approx(curves.yield_at([d1 - 1], [10])[0])
    with pytest.raises(ValueError):
        curves.yield_at([d0 - 1], [10])


def test_missing_tenor_on_some_dates_still_fits():
    df = _gov([(0.07, -0.01, 0.005, 0.003, 1.5, 8.0)] * 3, TENORS, noise=1e-5)
    df = df.drop(index=[3, 15])  # knock out two quotes
    curves = YieldCurves(df)
    assert len(curves.dates) == 3 and (curves.rmse < 2e-4).all()


def test_too_few_tenors_rejected():
    df = _gov([(0.07, -0.01, 0.005, 0.003, 1.5, 8.0)], [1, 5, 10])
    with pytest.raises(ValueError):
        YieldCurves(df)
