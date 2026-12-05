"""Input contract: aliases, unit fixes, row-level rejection with reasons, clear fatal errors."""

import shutil

import pandas as pd
import pytest

from bondval.cli import main
from bondval.data import DataError, load_market


@pytest.fixture()
def world_copy(small_world, tmp_path):
    dst = tmp_path / "w"
    shutil.copytree(small_world, dst)
    return dst


def test_loads_clean_world_and_rejects_out_of_scope_bonds(small_md):
    reasons = set(small_md.rejected["reason"])
    assert any("callable" in r for r in reasons)
    assert any("unsupported instrument" in r for r in reasons)
    assert small_md.trades["trade_date"].is_monotonic_increasing


def test_alternative_headers_and_percent_units(world_copy):
    b = pd.read_csv(world_copy / "bonds.csv").rename(columns={"coupon": "coupon_rate", "maturity_date": "maturity"})
    b["coupon_rate"] = b["coupon_rate"] * 100  # 8.25 instead of 0.0825
    b.to_csv(world_copy / "bonds.csv", index=False)
    t = pd.read_csv(world_copy / "trades.csv").rename(columns={"clean_price": "price", "trade_date": "date", "size_cr": "size"})
    t.to_csv(world_copy / "trades.csv", index=False)
    md = load_market(world_copy)
    assert md.bonds["coupon"].max() < 0.5
    assert any("percent" in n for n in md.notes)
    assert len(md.trades) > 100


def test_bad_rows_rejected_with_reasons_not_crash(world_copy):
    t = pd.read_csv(world_copy / "trades.csv")
    good = t.iloc[0].copy()
    bad = pd.DataFrame([
        {**good, "trade_id": 900001, "clean_price": -5},
        {**good, "trade_id": 900002, "isin": "NOPE"},
        {**good, "trade_id": 900003, "trade_date": "not-a-date"},
        {**good, "trade_id": 900004, "trade_date": "1990-01-01"},
        {**good, "trade_id": 900005, "size_cr": 0},
    ])
    dup = t.iloc[[1]].assign(trade_id=900006)
    pd.concat([t, bad, dup]).to_csv(world_copy / "trades.csv", index=False)
    md = load_market(world_copy)
    rej = md.rejected[md.rejected["source"] == "trades"].set_index("key")["reason"]
    assert rej["900001"] == "non-positive price"
    assert rej["900002"] == "unknown or rejected ISIN"
    assert rej["900003"] == "missing or unparseable field"
    assert rej["900004"] == "trade outside bond life"
    assert rej["900005"] == "non-positive size"
    assert rej["900006"] == "exact duplicate print"


def test_text_trade_ids_do_not_break_the_screen_scoring(world_copy, tmp_path):
    """Extra prints with text ids ("NSE-...") next to numeric ids in the answer key must not crash the run."""
    import json

    t = pd.read_csv(world_copy / "trades.csv")
    extra = t.iloc[:3].assign(trade_id=["NSE-1", "NSE-2", "NSE-3"])
    pd.concat([t, extra.assign(trade_date="1990-01-01")]).to_csv(world_copy / "trades.csv", index=False)
    out = tmp_path / "out"
    assert main(["run", "--data", str(world_copy), "--out", str(out)]) == 0
    screen = json.loads((out / "metrics.json").read_text())["data_quality"]["screen_vs_truth"]
    assert screen["clean_prints"] > 0


def test_missing_required_column_is_a_clear_error(world_copy):
    pd.read_csv(world_copy / "trades.csv").drop(columns=["size_cr"]).to_csv(world_copy / "trades.csv", index=False)
    with pytest.raises(DataError, match="size_cr"):
        load_market(world_copy)


def test_empty_and_missing_files(world_copy):
    (world_copy / "trades.csv").write_text("")
    with pytest.raises(DataError, match="empty"):
        load_market(world_copy)
    (world_copy / "gov_curve.csv").unlink()
    with pytest.raises(DataError):
        load_market(world_copy)


def test_ratings_optional_when_bonds_carry_rating(world_copy):
    r = pd.read_csv(world_copy / "ratings.csv").drop_duplicates("issuer_id")
    b = pd.read_csv(world_copy / "bonds.csv")
    b["rating"] = b["issuer_id"].map(r.set_index("issuer_id")["rating"])
    b.to_csv(world_copy / "bonds.csv", index=False)
    (world_copy / "ratings.csv").unlink()
    md = load_market(world_copy)
    assert md.ratings["notch"].notna().mean() > 0.9


def test_cli_exit_code_2_on_bad_input(tmp_path, capsys):
    assert main(["run", "--data", str(tmp_path), "--out", str(tmp_path / "out")]) == 2
    assert "input error" in capsys.readouterr().err


def _messy_indian_copy(src, dst):
    """The same market written the way Indian desks and Excel exports often write it."""
    dst.mkdir()
    ddmm = lambda s: pd.to_datetime(s).dt.strftime("%d-%m-%Y")  # noqa: E731
    b = pd.read_csv(src / "bonds.csv")
    b["coupon"] = (b["coupon"] * 100).round(6).astype(str) + "%"
    b["frequency"] = b["frequency"].map({1: "Annual", 2: "Semi-Annual", 4: "Quarterly", 12: "Monthly"})
    b["issue_date"], b["maturity_date"] = ddmm(b["issue_date"]), ddmm(b["maturity_date"])
    b["instrument_type"] = b["instrument_type"].map({"fixed": "Fixed Rate NCD"}).fillna(b["instrument_type"])
    b["callable"] = b["callable"].map({True: "Y", False: "N"})
    b["face_value"] = 100000.0
    b = b.rename(columns={"isin": "ISIN", "maturity_date": "Maturity Date", "issue_date": "Issue Date"})
    b.to_csv(dst / "bonds.csv", index=False, sep=";", encoding="cp1252")
    t = pd.read_csv(src / "trades.csv")
    t["trade_date"] = ddmm(t["trade_date"])
    t["clean_price"] = (t["clean_price"] * 1000).map(lambda x: f"{x:,.4f}")  # per bond, thousands separators
    t["isin"] = t["isin"].str.lower()
    t.rename(columns={"trade_date": "Trade Date", "clean_price": "Price"}).to_csv(dst / "trades.csv", index=False)
    g = pd.read_csv(src / "gov_curve.csv")
    g["date"] = ddmm(g["date"])
    g["tenor_years"] = g["tenor_years"].map(lambda y: f"{round(y * 12)}M" if y < 1 else f"{y:g}Y")
    g["yield"] = (g["yield"] * 100).round(10)
    g.to_csv(dst / "gov_curve.csv", index=False, sep="\t")
    r = pd.read_csv(src / "ratings.csv")
    r["date"] = ddmm(r["date"])
    agencies = ["CRISIL {} (Stable)", "[ICRA]{}", "IND {}/Positive", "CARE {}"]
    r["rating"] = [agencies[i % 4].format(x) for i, x in enumerate(r["rating"])]
    r.to_csv(dst / "ratings.csv", index=False)


def test_messy_real_world_formats_load_identically(small_world, tmp_path):
    """DD-MM-YYYY dates, '9.3%' coupons, 'Semi-Annual', ';'/tab separators, cp1252, agency-prefixed
    ratings, '10Y'/'6M' tenors, per-bond prices with thousands separators, odd headers: same market."""
    _messy_indian_copy(small_world, tmp_path / "messy")
    a, b = load_market(small_world), load_market(tmp_path / "messy")
    pd.testing.assert_frame_equal(
        a.bonds[["isin", "coupon", "frequency", "issue_date", "maturity_date"]].reset_index(drop=True),
        b.bonds[["isin", "coupon", "frequency", "issue_date", "maturity_date"]].reset_index(drop=True),
        check_exact=False, rtol=1e-9)
    cols = ["isin", "trade_date", "clean_price", "size_cr"]
    pd.testing.assert_frame_equal(a.trades[cols], b.trades[cols], check_exact=False, rtol=1e-9)
    pd.testing.assert_frame_equal(a.gov[["date", "tenor_years", "yield"]], b.gov[["date", "tenor_years", "yield"]],
                                  check_exact=False, rtol=1e-6)
    assert (a.ratings["rating"].to_numpy() == b.ratings["rating"].to_numpy()).all()
    assert set(a.rejected["reason"]) == set(b.rejected["reason"])


@pytest.mark.parametrize("raw,expected", [
    ("CRISIL AA+ (Stable)", "AA+"), ("[ICRA]AAA", "AAA"), ("IND A-/Negative", "A-"), ("CARE BBB (CE)", "BBB"),
    ("AA(SO)", "AA"), ("aa-", "AA-"), ("Brickwork BB+", "BB+"), ("A1+", "A1+"), ("D", "D"),
])
def test_rating_normalisation(raw, expected):
    from bondval.data import normalise_rating

    assert normalise_rating(raw) == expected


def test_ambiguous_day_month_order_is_reported(world_copy):
    from bondval.data import _to_date

    notes = []
    out = _to_date(pd.Series(["02/01/2024", "03/04/2024"]), "x", notes)
    assert list(out.dt.month) == [1, 4] and notes  # Indian day-first, and the assumption is reported
    out = _to_date(pd.Series(["01/13/2024", "02/01/2024"]), "x", [])
    assert list(out.dt.month) == [1, 2]  # a field > 12 in the second position proves month-first


@pytest.mark.parametrize("extra,msg", [
    (["--isin", "NOTANISIN"], "not found"),
    (["--date", "banana"], "not a date"),
    (["--date", "1999-01-01"], "precedes"),
    (["--date", "2099-01-01"], "matured"),
])
def test_value_command_refuses_impossible_requests_cleanly(small_world, small_md, capsys, extra, msg):
    isin = small_md.bonds["isin"].iloc[0]
    args = ["value", "--data", str(small_world), "--isin", isin] + extra
    if extra[0] == "--isin":
        args = ["value", "--data", str(small_world)] + extra
    assert main(args) == 2
    err = capsys.readouterr().err
    assert msg in err and "Traceback" not in err


def test_file_names_match_regardless_of_case(small_world, world_copy):
    # Windows / Excel exports often save `Trades.CSV`; the market must load exactly the same.
    for name in ("trades.csv", "gov_curve.csv"):
        (world_copy / name).rename(world_copy / name.capitalize().replace(".csv", ".CSV"))
    a, b = load_market(small_world), load_market(world_copy)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    pd.testing.assert_frame_equal(a.gov, b.gov)
