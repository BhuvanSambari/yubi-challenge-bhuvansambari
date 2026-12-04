"""Conformal layer: finite-sample formula, coverage on exchangeable data, nesting, pooling,
ACI under a shift, and an independent cross-check against MAPIE."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondval.conformal import LEVELS, AdaptiveConformal, MondrianConformal, conformal_lower_upper, intervals


def test_finite_sample_order_statistics():
    s = np.arange(1, 20, dtype=float)  # n = 19
    lo, hi = conformal_lower_upper(s, 0.1)  # k_hi = ceil(20*0.95)=19, k_lo = floor(20*0.05)=1
    assert (lo, hi) == (1.0, 19.0)
    lo, hi = conformal_lower_upper(s, 0.02)  # n too small for 98%: infinite
    assert lo == -np.inf and hi == np.inf


def _hetero(rng, n):
    x = rng.uniform(0, 1, n)
    sigma = 1 + 4 * x
    y = rng.standard_t(5, n) * sigma
    groups = (x > 0.5).astype(int)
    return y, sigma * rng.uniform(0.7, 1.3, n), groups


def test_marginal_and_group_coverage_on_exchangeable_data():
    covs = {lev: [] for lev in LEVELS}
    gcov = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        yc, sc, gc = _hetero(rng, 600)
        yt, stt, gt = _hetero(rng, 4000)
        mc = MondrianConformal().fit(yc / sc, gc)
        lq, hq = mc.tail_quantiles(gt)
        lo, hi = intervals(np.zeros(len(yt)), stt, lq, hq)
        for j, lev in enumerate(LEVELS):
            covs[lev].append(np.mean((yt >= lo[:, j]) & (yt <= hi[:, j])))
        gcov.append(min(np.mean(((yt >= lo[:, 2]) & (yt <= hi[:, 2]))[gt == g]) for g in (0, 1)))
    for lev in LEVELS:
        assert np.mean(covs[lev]) >= lev - 0.005  # guarantee: >= nominal on average
        assert np.mean(covs[lev]) <= lev + 0.02  # and not uselessly wide
    assert np.mean(gcov) >= 0.89


@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(-50, 50), min_size=30, max_size=300), st.integers(0, 3))
def test_property_ranges_nested_and_ordered(scores, ngroups):
    s = np.array(scores)
    g = np.arange(len(s)) % (ngroups + 1)
    mc = MondrianConformal(min_group=10).fit(s, g)
    lq, hq = mc.tail_quantiles(g[:20])
    assert (np.diff(lq, axis=1) <= 1e-12).all()  # lower bound falls as level rises
    assert (np.diff(hq, axis=1) >= -1e-12).all()  # upper bound rises as level rises
    assert (lq <= hq).all()


def test_small_group_is_pooled_with_neighbour():
    rng = np.random.default_rng(0)
    s = np.concatenate([rng.normal(0, 1, 300), rng.normal(0, 3, 300), rng.normal(0, 9, 5)])
    g = np.array([0] * 300 + [1] * 300 + [2] * 5)
    mc = MondrianConformal(min_group=80).fit(s, g)
    assert mc.mapping[2] == 1
    assert len(mc.by_group[2]) == 305


def test_aci_restores_coverage_after_variance_shift():
    rng = np.random.default_rng(1)
    n_days, per_day = 120, 30
    days = np.repeat(np.arange(n_days), per_day)
    scale = np.where(days >= 40, 2.5, 1.0)  # regime shift on day 40
    y = rng.normal(0, 1, len(days)) * scale
    mu, sig, grp = np.zeros(len(y)), np.ones(len(y)), np.zeros(len(y), dtype=int)
    calib = rng.normal(0, 1, 1000)
    lo_a, hi_a, _ = AdaptiveConformal(gamma=0.01).run(days, y, mu, sig, grp, calib, np.zeros(1000, dtype=int))
    mc = MondrianConformal().fit(calib, np.zeros(1000, dtype=int))
    lq, hq = mc.tail_quantiles(grp)
    lo_s, hi_s = intervals(mu, sig, lq, hq)
    late = days >= 70
    cov_static = np.mean(((y >= lo_s[:, 2]) & (y <= hi_s[:, 2]))[late])
    cov_aci = np.mean(((y >= lo_a[:, 2]) & (y <= hi_a[:, 2]))[late])
    assert cov_static < 0.65
    assert cov_aci > 0.85


def test_symmetric_case_matches_mapie_split_conformal():
    mapie = pytest.importorskip("mapie.regression")
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(3)
    X = rng.normal(size=(1200, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 1, 1200)
    model = LinearRegression().fit(X[:400], y[:400])
    Xc, yc, Xt = X[400:900], y[400:900], X[900:]
    scr = mapie.SplitConformalRegressor(estimator=model, confidence_level=0.9, prefit=True)
    scr.conformalize(Xc, yc)
    _, pis = scr.predict_interval(Xt)
    half_mapie = (pis[:, 1, 0] - pis[:, 0, 0]) / 2
    # Our order-statistic routine on |residual| at alpha'=2*alpha gives MAPIE's half-width.
    abs_r = np.sort(np.abs(yc - model.predict(Xc)))
    _, q = conformal_lower_upper(abs_r, 0.2)
    np.testing.assert_allclose(half_mapie, q, rtol=1e-10)
