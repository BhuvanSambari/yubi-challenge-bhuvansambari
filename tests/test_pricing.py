"""Pricing tests: QuantLib parity (golden fixtures + live), closed forms, and properties."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondval.pricing import CashflowTable, to_days

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "quantlib_golden.json").read_text())["cases"]


def table_for(cases) -> CashflowTable:
    bonds = pd.DataFrame(
        {
            "isin": [f"B{i}" for i in range(len(cases))],
            "coupon": [c["coupon"] for c in cases],
            "frequency": [c["frequency"] for c in cases],
            "issue_date": [c["issue"] for c in cases],
            "maturity_date": [c["maturity"] for c in cases],
        }
    )
    return CashflowTable.from_bonds(bonds)


def test_dirty_price_matches_quantlib_golden():
    t = table_for(GOLDEN)
    b = np.arange(len(GOLDEN))
    s = to_days([c["settle"] for c in GOLDEN])
    y = np.array([c["yield"] for c in GOLDEN])
    np.testing.assert_allclose(t.dirty_price(b, s, y), [c["ql_dirty"] for c in GOLDEN], rtol=0, atol=1e-9)


def test_modified_duration_matches_quantlib_golden():
    t = table_for(GOLDEN)
    b = np.arange(len(GOLDEN))
    s = to_days([c["settle"] for c in GOLDEN])
    y = np.array([c["yield"] for c in GOLDEN])
    np.testing.assert_allclose(
        t.modified_duration(b, s, y), [c["ql_modified_duration"] for c in GOLDEN], rtol=0, atol=1e-9
    )


def test_yield_inversion_matches_quantlib_roundtrip():
    t = table_for(GOLDEN)
    b = np.arange(len(GOLDEN))
    s = to_days([c["settle"] for c in GOLDEN])
    y = np.array([c["yield"] for c in GOLDEN])
    clean = t.clean_price(b, s, y)
    back = t.yield_from_clean(b, s, clean)
    np.testing.assert_allclose(back, [c["ql_yield_roundtrip"] for c in GOLDEN], atol=1e-10)


def test_live_quantlib_parity_if_installed():
    ql = pytest.importorskip("QuantLib")
    from bondval.conventions import bond_cashflows

    flows = bond_cashflows(0.0915, date(2022, 6, 30), date(2031, 6, 30), 2)
    leg = ql.Leg([ql.SimpleCashFlow(cf.amount, ql.Date(cf.due_date.day, cf.due_date.month, cf.due_date.year)) for cf in flows])
    rate = ql.InterestRate(0.0843, ql.Actual365Fixed(), ql.Compounded, ql.Annual)
    s = ql.Date(17, 9, 2025)
    expected = ql.CashFlows.npv(leg, rate, False, s, s)
    t = table_for([{"coupon": 0.0915, "frequency": 2, "issue": "2022-06-30", "maturity": "2031-06-30"}])
    got = t.dirty_price(np.array([0]), to_days(["2025-09-17"]), np.array([0.0843]))[0]
    assert got == pytest.approx(expected, abs=1e-10)


def test_zero_coupon_closed_form():
    t = table_for([{"coupon": 0.0, "frequency": 1, "issue": "2020-01-01", "maturity": "2030-01-01"}])
    s = to_days(["2025-01-01"])
    days = (date(2030, 1, 1) - date(2025, 1, 1)).days
    assert t.clean_price(np.array([0]), s, np.array([0.07]))[0] == pytest.approx(100 * 1.07 ** (-days / 365), abs=1e-12)


def test_accrued_zero_on_coupon_date_and_full_just_before():
    t = table_for([{"coupon": 0.08, "frequency": 1, "issue": "2020-04-01", "maturity": "2030-04-01"}])
    b = np.array([0])
    assert t.accrued(b, to_days(["2025-04-01"]))[0] == pytest.approx(0.0)
    assert t.accrued(b, to_days(["2025-03-31"]))[0] == pytest.approx(8.0 * 364 / 365)
    assert t.accrued(b, to_days(["2019-01-01"]))[0] == 0.0  # before issue
    assert t.accrued(b, to_days(["2031-01-01"]))[0] == 0.0  # after maturity


bond_strategy = st.fixed_dictionaries(
    {
        "coupon": st.floats(0.0, 0.18),
        "frequency": st.sampled_from([1, 2, 4]),
        "years": st.integers(1, 20),
        "settle_frac": st.floats(0.0, 0.98),
        "y": st.floats(-0.01, 0.40),
    }
)


def _make(case):
    issue = date(2015, 3, 10)
    mat = date(2015 + case["years"], 3, 10)
    t = table_for([{"coupon": case["coupon"], "frequency": case["frequency"], "issue": issue, "maturity": mat}])
    settle = issue.toordinal() + int(case["settle_frac"] * (mat.toordinal() - issue.toordinal()))
    s = np.array([settle - date(1970, 1, 1).toordinal()])
    return t, s


@settings(max_examples=150, deadline=None)
@given(bond_strategy)
def test_property_yield_roundtrip(case):
    t, s = _make(case)
    b = np.array([0])
    clean = t.clean_price(b, s, np.array([case["y"]]))
    assert t.yield_from_clean(b, s, clean)[0] == pytest.approx(case["y"], abs=1e-9)


@settings(max_examples=150, deadline=None)
@given(bond_strategy)
def test_property_price_positive_decreasing_and_convex_in_yield(case):
    t, s = _make(case)
    b = np.zeros(3, dtype=int)
    ss = np.repeat(s, 3)
    y = case["y"]
    h = 0.005
    p = t.dirty_price(b, ss, np.array([y - h, y, y + h]))
    assert (p > 0).all()
    assert p[0] > p[1] > p[2]
    assert p[0] + p[2] - 2 * p[1] >= -1e-9  # convexity


def test_vectorised_equals_one_by_one():
    t = table_for(GOLDEN[:20])
    b = np.arange(20)
    s = to_days([c["settle"] for c in GOLDEN[:20]])
    y = np.array([c["yield"] for c in GOLDEN[:20]])
    batch = t.clean_price(b, s, y)
    single = [t.clean_price(b[i : i + 1], s[i : i + 1], y[i : i + 1])[0] for i in range(20)]
    np.testing.assert_allclose(batch, single, atol=1e-12)


def test_impossible_price_raises_clear_error():
    t = table_for([{"coupon": 0.08, "frequency": 1, "issue": "2020-01-01", "maturity": "2030-01-01"}])
    with pytest.raises(ValueError, match="no yield"):
        t.yield_from_clean(np.array([0]), to_days(["2025-01-01"]), np.array([1e6]))
