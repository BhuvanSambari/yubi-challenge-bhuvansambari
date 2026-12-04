"""Indian corporate-bond market conventions (SEBI).

Implemented rules (see docs/DECISIONS.md for sources):

* Day count Actual/Actual for interest (SEBI, 2007; reiterated 2013).
* Leap-year rule (SEBI circular CIR/IMD/DF-1/122/2016): if 29 February falls inside the
  one-year period, that whole year is counted as 366 days, whatever the coupon frequency.
  One-year periods are anchored on the maturity date's anniversaries.
* Coupon falling on a non-business day is paid on the next business day; redemption falling
  on a non-business day is paid on the previous business day. Amounts are not changed.
* Yield/price maths uses the scheduled (unadjusted) due dates (SEBI RFQ circular, May 2025).

Only plain fixed-coupon bullet bonds are supported; anything else is rejected upstream.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

SUPPORTED_FREQUENCIES = (1, 2, 4, 12)


def add_months(d: date, months: int) -> date:
    """Shift a date by whole months, clamping the day to the month's length."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def contains_feb29(start: date, end: date) -> bool:
    """True if 29 February lies in the half-open interval [start, end)."""
    for year in range(start.year, end.year + 1):
        if calendar.isleap(year):
            feb29 = date(year, 2, 29)
            if start <= feb29 < end:
                return True
    return False


def year_basis(period_start: date, period_end: date, maturity: date) -> int:
    """365 or 366 for a coupon period, using the SEBI leap-year rule.

    The one-year window is the maturity anniversary year that contains the period.
    Periods generated from the maturity date never straddle two anniversary windows.
    """
    years_back = 0
    window_end = maturity
    while add_months(maturity, -12 * (years_back + 1)) >= period_end:
        years_back += 1
    window_end = add_months(maturity, -12 * years_back)
    window_start = add_months(maturity, -12 * (years_back + 1))
    if not (window_start <= period_start and period_end <= window_end):
        raise ValueError("coupon period straddles two anniversary years; schedule is irregular")
    return 366 if contains_feb29(window_start, window_end) else 365


def coupon_schedule(issue: date, maturity: date, frequency: int) -> list[tuple[date, date]]:
    """Unadjusted coupon periods (start, end], generated backward from maturity.

    A short first period (stub) starting on the issue date is allowed.
    """
    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(f"unsupported coupon frequency {frequency}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue date")
    step = 12 // frequency
    ends: list[date] = []
    k = 0
    while True:
        d = add_months(maturity, -step * k)
        if d <= issue:
            break
        ends.append(d)
        k += 1
    ends.reverse()
    starts = [issue] + ends[:-1]
    return list(zip(starts, ends, strict=True))


def coupon_amount(rate: float, face: float, start: date, end: date, maturity: date) -> float:
    """Interest for one period: face * rate * actual_days / (365 or 366)."""
    days = (end - start).days
    return face * rate * days / year_basis(start, end, maturity)


def is_business_day(d: date, holidays: frozenset[date] = frozenset()) -> bool:
    return d.weekday() < 5 and d not in holidays


def next_business_day(d: date, holidays: frozenset[date] = frozenset()) -> date:
    while not is_business_day(d, holidays):
        d += timedelta(days=1)
    return d


def previous_business_day(d: date, holidays: frozenset[date] = frozenset()) -> date:
    while not is_business_day(d, holidays):
        d -= timedelta(days=1)
    return d


@dataclass(frozen=True)
class Cashflow:
    due_date: date  # scheduled date, used for discounting
    payment_date: date  # business-day adjusted date, when cash actually moves
    period_start: date
    coupon: float
    principal: float

    @property
    def amount(self) -> float:
        return self.coupon + self.principal


def bond_cashflows(
    rate: float,
    issue: date,
    maturity: date,
    frequency: int,
    face: float = 100.0,
    holidays: frozenset[date] = frozenset(),
) -> list[Cashflow]:
    """Full cash-flow schedule of a fixed-coupon bullet bond under SEBI conventions."""
    periods = coupon_schedule(issue, maturity, frequency)
    flows = []
    for start, end in periods:
        is_last = end == maturity
        pay = previous_business_day(end, holidays) if is_last else next_business_day(end, holidays)
        flows.append(
            Cashflow(
                due_date=end,
                payment_date=pay,
                period_start=start,
                coupon=coupon_amount(rate, face, start, end, maturity),
                principal=face if is_last else 0.0,
            )
        )
    return flows
