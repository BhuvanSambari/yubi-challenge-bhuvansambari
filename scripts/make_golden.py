"""Generate QuantLib golden fixtures for the pricing parity tests.

QuantLib is an independent C++ implementation. For each random bond we hand QuantLib the
same scheduled cash flows and ask it for the dirty price, the yield and the modified duration
under Actual/365 annual compounding. The test suite compares our NumPy engine against these
numbers, so the runtime image never needs QuantLib.

Run:  make golden   (writes tests/fixtures/quantlib_golden.json)
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

import QuantLib as ql

from bondval.conventions import bond_cashflows

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "quantlib_golden.json"


def qdate(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def main(n: int = 80, seed: int = 7) -> None:
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        issue = date(2015, 1, 1) + timedelta(days=rng.randrange(0, 3000))
        maturity = issue + timedelta(days=rng.randrange(400, 15 * 365))
        coupon = round(rng.uniform(0.05, 0.12), 4)
        freq = rng.choice([1, 2, 4])
        settle = issue + timedelta(days=rng.randrange(0, (maturity - issue).days - 1))
        y = round(rng.uniform(0.03, 0.15), 5)
        flows = bond_cashflows(coupon, issue, maturity, freq)
        leg = ql.Leg([ql.SimpleCashFlow(cf.amount, qdate(cf.due_date)) for cf in flows])
        rate = ql.InterestRate(y, ql.Actual365Fixed(), ql.Compounded, ql.Annual)
        s = qdate(settle)
        npv = ql.CashFlows.npv(leg, rate, False, s, s)
        dur = ql.CashFlows.duration(leg, rate, ql.Duration.Modified, False, s)
        back = ql.CashFlows.yieldRate(
            leg, npv, ql.Actual365Fixed(), ql.Compounded, ql.Annual, False, s, s, 1e-14, 200, 0.05
        )
        cases.append(
            {
                "issue": issue.isoformat(),
                "maturity": maturity.isoformat(),
                "coupon": coupon,
                "frequency": freq,
                "settle": settle.isoformat(),
                "yield": y,
                "ql_dirty": npv,
                "ql_modified_duration": dur,
                "ql_yield_roundtrip": back,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"quantlib_version": ql.__version__, "cases": cases}, indent=1))
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
