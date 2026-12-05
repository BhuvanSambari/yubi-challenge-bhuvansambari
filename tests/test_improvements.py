"""Guarantees for the second-round improvements: online bias correction, Kalman history features,
shrunk asymmetric tails and adaptive (ACI) ranges in the valuation output."""

import numpy as np
import pandas as pd
import pytest

from bondval.conformal import MondrianConformal
from bondval.features import MarketState
from bondval.online import OnlineBias
from bondval.pipeline import evaluate, load_protocol, split_days

from .test_invariants import _copy

SPLIT = load_protocol()["split"]


# ---- online bias correction ------------------------------------------------------------------
def test_online_bias_uses_only_strictly_earlier_days():
    rng = np.random.default_rng(0)
    days = np.sort(rng.integers(0, 100, 400))
    res = rng.normal(3.0, 5.0, 400)
    full = OnlineBias().fit(days, res)
    q = np.arange(0, 101)
    for cut in (20, 50, 80):
        past = OnlineBias().fit(days[days < cut], res[days < cut])
        # prints on or after `cut` (including same-day prints) cannot change the correction for `cut`
        assert np.allclose(full.correction(q[q <= cut]), past.correction(q[q <= cut]))


def test_online_bias_matches_hand_computed_ewma():
    ob = OnlineBias(half_life=10, strength=1.0).fit(np.array([0, 0, 5]), np.array([2.0, 4.0, 10.0]))
    lam = 0.5 ** (1 / 10)
    # day 5 sees only day-0 prints: mean 3
    assert ob.correction(np.array([5]))[0] == pytest.approx(3.0)
    # day 8 sees day-0 prints decayed by lam^8 and the day-5 print decayed by lam^3
    num, den = 6 * lam**8 + 10 * lam**3, 2 * lam**8 + lam**3
    assert ob.correction(np.array([8]))[0] == pytest.approx(num / den)
    assert ob.correction(np.array([0]))[0] == 0.0  # nothing before the first day


def test_online_bias_removes_a_persistent_offset():
    days = np.repeat(np.arange(60), 5)
    res = np.full(len(days), 8.0)  # model reads 8 bp too low for weeks
    c = OnlineBias(strength=0.5).fit(days, res).correction(np.array([59]))
    assert c[0] == pytest.approx(4.0)  # half-strength correction


# ---- Kalman history features ---------------------------------------------------------------
def test_kalman_parameters_use_training_prints_only(small_md):
    cal = pd.to_datetime(pd.Series(sorted(small_md.gov["date"].unique()))).values.astype("datetime64[D]").astype(np.int64)
    sd = split_days(cal, SPLIT)
    a = MarketState.build(small_md, fit_end_day=sd["b_end"])
    t = small_md.trades.copy()
    future = t["trade_date"] > pd.to_datetime(sd["b_end"], unit="D")
    t.loc[future, "clean_price"] *= np.random.default_rng(1).uniform(0.95, 1.05, future.sum())
    b = MarketState.build(_copy(small_md, trades=t), fit_end_day=sd["b_end"])
    assert (a.kf_q, a.kf_r, a.kf_p0) == (b.kf_q, b.kf_r, b.kf_p0)
    assert a.kf_q > 0 and a.kf_r > 0 and a.kf_p0 > 0


def test_kalman_features_are_finite_and_uncertainty_grows_with_staleness(small_engine):
    engine = small_engine[0]
    st = engine.state
    cal = st.calendar
    isins = st.md.bonds["isin"].to_numpy()[:60]
    f = st.features(np.repeat(isins, 2), np.tile([cal[int(0.8 * len(cal))], cal[int(0.95 * len(cal))]], 60))
    assert np.isfinite(f["kf_sd"]).all() and np.isfinite(f["kf_minus_last"]).all()
    own = f[f["has_own"] == 1]
    # for the same last print, more elapsed days means more uncertainty
    pairs = own.groupby("isin").filter(lambda g: g["days_since"].nunique() == 2 and len(g) == 2)
    for _, g in pairs.groupby("isin"):
        g = g.sort_values("days_since")
        if g["last_spread"].iloc[0] == g["last_spread"].iloc[1]:
            assert g["kf_sd"].iloc[1] >= g["kf_sd"].iloc[0]


# ---- shrunk asymmetric tails ---------------------------------------------------------------
def test_tail_shrinkage_nested_finite_and_vanishes_with_data():
    rng = np.random.default_rng(3)
    s = np.concatenate([rng.normal(0, 1, 2000), rng.normal(0, 1, 90)])
    g = np.r_[np.zeros(2000, int), np.ones(90, int)]
    lv = (0.5, 0.8, 0.9, 0.95, 0.99)
    for k in (0.0, 5.0, 50.0):
        lo, hi = MondrianConformal(shrink_k=k).fit(s, g).tail_quantiles(np.array([0, 1]), lv)
        assert np.isfinite(lo).all() and np.isfinite(hi).all()
        assert (np.diff(lo, axis=1) <= 1e-12).all() and (np.diff(hi, axis=1) >= -1e-12).all()
    # with lots of data at a moderate level the shrinkage weight is ~1: same as no shrinkage
    a = MondrianConformal(shrink_k=0.0).fit(s, g).tail_quantiles(np.array([0]), (0.5,))
    b = MondrianConformal(shrink_k=5.0).fit(s, g).tail_quantiles(np.array([0]), (0.5,))
    assert np.allclose(a[0], b[0], atol=0.01) and np.allclose(a[1], b[1], atol=0.01)


# ---- adaptive ranges in the valuation output -------------------------------------------------
def test_valuations_carry_nested_adaptive_ranges(small_md, small_world):
    r = evaluate(small_md, small_world, seed=0)
    engine = r["engine"]
    st = engine.state
    day = int(st.calendar[-1])
    alive = st.md.bonds["isin"].to_numpy()[st.cft.maturity > day + 30][:80]
    v = engine.value(alive, np.full(len(alive), day))
    for k in (50, 80, 90, 95, 99):
        for side in ("spread", "price"):
            assert f"{side}_lo_{k}_adaptive" in v and f"{side}_hi_{k}_adaptive" in v
    lo = v[[f"spread_lo_{k}_adaptive" for k in (50, 80, 90, 95, 99)]].to_numpy()
    hi = v[[f"spread_hi_{k}_adaptive" for k in (50, 80, 90, 95, 99)]].to_numpy()
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    assert (np.diff(lo, axis=1) <= 1e-9).all() and (np.diff(hi, axis=1) >= -1e-9).all()
    assert (v["price_lo_90_adaptive"] <= v["price_hi_90_adaptive"]).all()
