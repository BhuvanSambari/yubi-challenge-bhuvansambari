"""SEBI convention tests. Expected values are worked by hand from the circular's rules,
not produced by the code under test."""

from datetime import date

import pytest

from bondval.conventions import (
    bond_cashflows,
    contains_feb29,
    coupon_amount,
    coupon_schedule,
    next_business_day,
    previous_business_day,
    year_basis,
)


def test_annual_coupon_is_exactly_rate_times_face_in_leap_and_normal_years():
    # 2023-04-01 -> 2024-04-01 contains 29 Feb 2024: 366 days / 366 basis.
    assert coupon_amount(0.08, 100, date(2023, 4, 1), date(2024, 4, 1), date(2025, 4, 1)) == pytest.approx(8.0)
    # 2024-04-01 -> 2025-04-01: 365 / 365.
    assert coupon_amount(0.08, 100, date(2024, 4, 1), date(2025, 4, 1), date(2025, 4, 1)) == pytest.approx(8.0)


def test_semiannual_leap_rule_applies_to_whole_one_year_period():
    mat = date(2025, 4, 1)
    # Window 2023-04-01..2024-04-01 holds 29 Feb 2024 -> both halves use 366.
    assert coupon_amount(0.08, 100, date(2023, 4, 1), date(2023, 10, 1), mat) == pytest.approx(8 * 183 / 366)
    assert coupon_amount(0.08, 100, date(2023, 10, 1), date(2024, 4, 1), mat) == pytest.approx(8 * 183 / 366)
    # Window 2024-04-01..2025-04-01 has no leap day -> 365.
    assert coupon_amount(0.08, 100, date(2024, 4, 1), date(2024, 10, 1), mat) == pytest.approx(8 * 183 / 365)
    assert coupon_amount(0.08, 100, date(2024, 10, 1), date(2025, 4, 1), mat) == pytest.approx(8 * 182 / 365)


def test_first_half_of_leap_window_uses_366_even_though_feb29_is_in_second_half():
    assert year_basis(date(2023, 4, 1), date(2023, 10, 1), date(2025, 4, 1)) == 366


def test_short_first_stub_period():
    sched = coupon_schedule(date(2024, 1, 15), date(2026, 4, 1), 1)
    assert sched[0] == (date(2024, 1, 15), date(2024, 4, 1))
    assert sched[-1] == (date(2025, 4, 1), date(2026, 4, 1))
    stub = coupon_amount(0.09, 100, date(2024, 1, 15), date(2024, 4, 1), date(2026, 4, 1))
    assert stub == pytest.approx(9 * 77 / 366)


def test_business_day_rules_coupon_following_redemption_preceding():
    # Maturity on Saturday 2026-08-15 -> redemption paid Friday 14th.
    flows = bond_cashflows(0.08, date(2021, 8, 15), date(2026, 8, 15), 1)
    assert flows[-1].due_date == date(2026, 8, 15)
    assert flows[-1].payment_date == date(2026, 8, 14)
    # Coupon due Sunday 2021-... : find one that falls on a weekend and check it rolls forward.
    for cf in flows[:-1]:
        if cf.due_date.weekday() >= 5:
            assert cf.payment_date > cf.due_date and cf.payment_date.weekday() < 5
    assert next_business_day(date(2026, 12, 5)) == date(2026, 12, 7)  # Sat -> Mon
    assert previous_business_day(date(2026, 12, 6)) == date(2026, 12, 4)  # Sun -> Fri


def test_principal_only_on_last_flow_and_amounts_positive():
    flows = bond_cashflows(0.075, date(2020, 3, 10), date(2030, 3, 10), 2)
    assert len(flows) == 20
    assert all(cf.principal == 0 for cf in flows[:-1]) and flows[-1].principal == 100
    assert all(cf.coupon > 0 for cf in flows)


def test_contains_feb29_half_open_interval():
    assert contains_feb29(date(2024, 2, 29), date(2024, 3, 1))
    assert not contains_feb29(date(2024, 3, 1), date(2025, 2, 28))
    assert not contains_feb29(date(2024, 1, 1), date(2024, 2, 29))


@pytest.mark.parametrize("freq", [3, 6, 0])
def test_unsupported_frequency_rejected(freq):
    with pytest.raises(ValueError):
        coupon_schedule(date(2020, 1, 1), date(2025, 1, 1), freq)


def test_maturity_before_issue_rejected():
    with pytest.raises(ValueError):
        coupon_schedule(date(2025, 1, 1), date(2020, 1, 1), 1)
