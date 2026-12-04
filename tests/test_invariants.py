"""System invariants on a full fitted engine (small simulated world).

* no look-ahead: rewriting the future cannot move a past valuation (bit-for-bit)
* manipulation: one tiny off-market print cannot move the valuation
* determinism and input-order invariance
* metamorphic: a parallel +50 bp move in every trade shifts estimates by +50 bp
* ordering: lower <= estimate <= upper in spread AND price space; no NaN; ranges nested
* the engine never imports the simulator (no peeking at the data generator)
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bondval.data import MarketData
from bondval.features import MarketState
from bondval.pipeline import Engine, fit_engine, load_protocol

SPLIT = load_protocol()["split"]
SRC = Path(__file__).resolve().parents[1] / "src" / "bondval"


def _queries(engine, frac_lo=0.80, frac_hi=0.86, n=150, seed=0):
    st = engine.state
    cal = st.calendar
    days = cal[int(frac_lo * len(cal)) : int(frac_hi * len(cal))]
    rng = np.random.default_rng(seed)
    d = rng.choice(days, n)
    alive = st.md.bonds["isin"].to_numpy()
    isins = rng.choice(alive, n)
    b = st.cft.index_of(isins)
    ok = (st.cft.maturity[b] > d + 30) & (st.cft.issue[b] < d)
    return isins[ok], d[ok]


def _copy(md: MarketData, trades=None, gov=None) -> MarketData:
    return MarketData(bonds=md.bonds.copy(), trades=(trades if trades is not None else md.trades.copy()),
                      gov=(gov if gov is not None else md.gov.copy()), ratings=md.ratings.copy(), rejected=md.rejected, notes=[])


def test_engine_never_imports_simulator():
    offenders = []
    for py in SRC.glob("*.py"):
        if py.name == "cli.py":  # the CLI may *generate* data on request; the engine may not
            continue
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(n.split(".")[0] == "simulator" for n in names):
                offenders.append(py.name)
    assert offenders == []


def test_ranges_ordered_nested_and_finite(small_engine):
    engine = small_engine[0]
    isins, days = _queries(engine)
    v = engine.value(isins, days)
    num = v.select_dtypes("number").drop(columns=["days_since", "notch"])
    assert np.isfinite(num.to_numpy()).all()
    for k in (50, 80, 90, 95, 99):
        assert (v[f"spread_lo_{k}"] <= v["spread_bps"] + 1e-9).all() and (v["spread_bps"] <= v[f"spread_hi_{k}"] + 1e-9).all()
        assert (v[f"price_lo_{k}"] <= v["clean_price"] + 1e-9).all() and (v["clean_price"] <= v[f"price_hi_{k}"] + 1e-9).all()
    for a, b in ((50, 80), (80, 90), (90, 95), (95, 99)):
        assert (v[f"spread_lo_{b}"] <= v[f"spread_lo_{a}"] + 1e-9).all() and (v[f"spread_hi_{b}"] >= v[f"spread_hi_{a}"] - 1e-9).all()
        assert (v[f"price_lo_{b}"] <= v[f"price_lo_{a}"] + 1e-9).all()
    assert (v["clean_price"] > 0).all()


def test_no_lookahead_future_rewrite_cannot_move_past_valuations(small_md, small_engine):
    engine, _, sd, _ = small_engine
    cal = engine.state.calendar
    cutoff = int(cal[int(0.86 * len(cal))])
    assert cutoff > sd["c_end"]  # models and matrix are fitted strictly before the cutoff
    t = small_md.trades.copy()
    future = t["trade_date"] > pd.to_datetime(cutoff, unit="D")
    rng = np.random.default_rng(5)
    t.loc[future, "clean_price"] = t.loc[future, "clean_price"] * rng.uniform(0.9, 1.1, future.sum())
    t = t.drop(t[future].sample(frac=0.5, random_state=1).index)
    g = small_md.gov.copy()
    g.loc[g["date"] > pd.to_datetime(cutoff, unit="D"), "yield"] += 0.01
    engine2 = fit_engine(_copy(small_md, trades=t, gov=g), SPLIT, seed=0)[0]
    isins, days = _queries(engine, 0.80, 0.86)
    assert (days <= cutoff).all()
    a, b = engine.value(isins, days), engine2.value(isins, days)
    pd.testing.assert_frame_equal(a, b)


def test_single_tiny_off_market_print_cannot_move_valuation(small_md, small_engine):
    engine = small_engine[0]
    st = engine.state
    obs = st.obs[(st.obs["day"] > st.calendar[int(0.82 * len(st.calendar))])]
    row = obs.iloc[len(obs) // 2]
    isin = row["isin"]
    cal = st.calendar
    t_day = int(cal[np.searchsorted(cal, row["day"]) + 3])
    inject_day = int(cal[np.searchsorted(cal, t_day) - 1])
    before = engine.value(np.array([isin]), np.array([t_day]))["spread_bps"].iloc[0]
    b = st.cft.index_of([isin])
    tau = (st.cft.maturity[b] - inject_day) / 365.0
    y_fake = st.curves.yield_at(np.array([inject_day]), tau) + (before + 250) / 1e4
    price = st.cft.clean_price(b, np.array([inject_day]), y_fake)[0]
    fake = pd.DataFrame([{"trade_id": 10_000_000, "isin": isin, "trade_date": pd.to_datetime(inject_day, unit="D"),
                          "clean_price": price, "size_cr": 0.2}])
    trades2 = pd.concat([small_md.trades, fake], ignore_index=True).sort_values(["trade_date", "isin", "trade_id"], kind="mergesort")
    st2 = MarketState.build(_copy(small_md, trades=trades2.reset_index(drop=True)), fit_end_day=st.fit_end)
    after = Engine(st2, engine.model, engine.conformal).value(np.array([isin]), np.array([t_day]))["spread_bps"].iloc[0]
    assert st2.trades.loc[st2.trades["trade_id"] == 10_000_000, "status"].iloc[0] == "quarantined"
    assert abs(after - before) < 2.0


def test_deterministic_and_input_order_invariant(small_md, small_engine):
    engine = small_engine[0]
    shuffled = small_md.trades.sample(frac=1.0, random_state=3).sort_values(["trade_date", "isin", "trade_id"], kind="mergesort")
    bonds = small_md.bonds.sample(frac=1.0, random_state=4).reset_index(drop=True)
    md2 = MarketData(bonds=bonds, trades=shuffled.reset_index(drop=True), gov=small_md.gov.sample(frac=1.0, random_state=5),
                     ratings=small_md.ratings.sample(frac=1.0, random_state=6).sort_values(["issuer_id", "date"], kind="mergesort"),
                     rejected=small_md.rejected, notes=[])
    engine2 = fit_engine(md2, SPLIT, seed=0)[0]
    isins, days = _queries(engine)
    a = engine.value(isins, days).reset_index(drop=True)
    b = engine2.value(isins, days).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-9)


@pytest.mark.slow
def test_metamorphic_parallel_spread_shift(small_md, small_engine):
    engine = small_engine[0]
    st = engine.state
    t = small_md.trades.copy()
    b = st.cft.index_of(t["isin"])
    d = t["trade_date"].values.astype("datetime64[D]").astype(np.int64)
    y = st.cft.yield_from_clean(b, d, t["clean_price"].to_numpy(), on_fail="nan")
    ok = np.isfinite(y)
    t.loc[ok, "clean_price"] = st.cft.clean_price(b[ok], d[ok], y[ok] + 0.005)
    engine2 = fit_engine(_copy(small_md, trades=t), SPLIT, seed=0)[0]
    isins, days = _queries(engine)
    diff = engine2.value(isins, days)["spread_bps"].to_numpy() - engine.value(isins, days)["spread_bps"].to_numpy()
    assert abs(np.median(diff) - 50) < 1.0
    assert np.mean(np.abs(diff - 50) < 5) > 0.9
