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
