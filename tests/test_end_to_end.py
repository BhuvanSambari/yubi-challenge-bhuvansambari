"""End-to-end: CLI run on a fresh simulated world, output contract, statistical coverage across
seeds, and the repository / submission structure the graders automate against."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bondval.cli import main
from bondval.data import load_market
from bondval.pipeline import evaluate
from simulator.market import MarketConfig, write_market

from .conftest import SMALL

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_cli_run_writes_complete_outputs(small_world, tmp_path, capsys):
    out = tmp_path / "reports"
    assert main(["run", "--data", str(small_world), "--out", str(out)]) == 0
    for name in ("metrics.json", "valuations.csv", "report.html", "calibration.svg", "rejected_rows.csv"):
        assert (out / name).exists(), name
    m = json.loads((out / "metrics.json").read_text())
    assert {"model", "baselines", "pass_bars", "calibration_curve", "benchmark", "fair_value"} <= set(m)
    v = pd.read_csv(out / "valuations.csv")
    expected = {"isin", "valuation_date", "spread_bps", "clean_price", "price_lo_90", "price_hi_90", "price_lo_99", "price_hi_99", "flags"}
    assert expected <= set(v.columns)
    assert v["clean_price"].notna().all()
    assert "pass bars" in capsys.readouterr().out


@pytest.mark.slow
def test_coverage_holds_across_unseen_seeds(tmp_path):
    covs, worst = [], []
    for seed in (11, 12, 13):
        d = tmp_path / str(seed)
        write_market(MarketConfig(seed=seed, **SMALL), d)
        res = evaluate(load_market(d), d, seed=0, run_aci=False)["results"]
        covs.append(res["model"]["coverage_90"])
        worst.append(min(r["coverage_90"] for r in res["by_liquidity"]))
        assert res["model"]["nesting_violations"] == 0
        assert res["model"]["mae_bps"] < res["baselines"]["last_trade"]["mae_bps"]
    assert 0.86 <= np.mean(covs) <= 0.95
    assert min(worst) >= 0.75  # small worlds: per-group samples are tiny, so the bar is looser here


def test_repository_structure_matches_required_schema():
    for p in ("README.md", "SUBMISSION.md", "Dockerfile", "src", "tests"):
        assert (ROOT / p).exists(), p
    assert "make run" in (ROOT / "README.md").read_text()


def test_submission_md_template_and_word_limit():
    text = (ROOT / "SUBMISSION.md").read_text()
    words = len(re.findall(r"\S+", text))
    assert words <= 800, f"SUBMISSION.md has {words} words (limit 800)"
    for header in ("Problem Definition", "Solution Approach", "User Interface", "System Architecture",
                   "Invariants", "Empirical Benchmarks", "Trade-Off", "AI Assistance Audit Log"):
        assert header.lower() in text.lower(), header


def test_small_market_degrades_to_anchor_model_with_valid_ranges(tmp_path, capsys):
    """Grace condition: too little history for LightGBM must not crash; the engine falls back to
    the anchor and still returns ordered, nested, finite ranges."""
    world = tmp_path / "small"
    write_market(MarketConfig(seed=31, n_issuers=25, n_bonds=70, n_days=400, shock_day=330), world)
    out = tmp_path / "out"
    assert main(["run", "--data", str(world), "--out", str(out)]) == 0
    res = json.loads((out / "metrics.json").read_text())
    assert res["model_mode"] == "anchor_only"
    assert "anchor_only" in capsys.readouterr().out
    assert res["model"]["nesting_violations"] == 0
    val = pd.read_csv(out / "valuations.csv")
    assert np.isfinite(val[["spread_lo_99", "spread_hi_99"]].to_numpy()).all()
    assert (val["spread_lo_90"] <= val["spread_hi_90"]).all()


def test_too_short_history_is_a_clean_input_error(tmp_path, capsys):
    world = tmp_path / "tiny"
    write_market(MarketConfig(seed=32, n_issuers=10, n_bonds=25, n_days=120, shock_day=100), world)
    assert main(["run", "--data", str(world), "--out", str(tmp_path / "out")]) == 2
    assert "input error" in capsys.readouterr().err


@pytest.mark.parametrize("n_days", [1, 7])
def test_snapshot_or_few_days_of_data_is_a_clean_input_error(tmp_path, capsys, n_days):
    """A single day (or a week) of a real market: nothing to calibrate ranges on, so the engine must
    refuse with one line and exit code 2, never a traceback or made-up ranges."""
    src = ROOT / "data" / "sample"
    gov = pd.read_csv(src / "gov_curve.csv")
    first = sorted(gov["date"].unique())[-n_days]
    snap = tmp_path / "snap"
    snap.mkdir()
    trades = pd.read_csv(src / "trades.csv")
    trades[trades["trade_date"] >= first].to_csv(snap / "trades.csv", index=False)
    gov[gov["date"] >= first].to_csv(snap / "gov_curve.csv", index=False)
    for name in ("bonds.csv", "ratings.csv"):
        (snap / name).write_bytes((src / name).read_bytes())
    assert main(["run", "--data", str(snap), "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "input error" in err and "Traceback" not in err


@pytest.mark.slow
def test_value_command_explains_one_bond(small_world, capsys):
    v = pd.read_csv(small_world / "trades.csv")["isin"].value_counts().index[0]  # an actively traded bond
    assert main(["value", "--data", str(small_world), "--isin", v]) == 0
    out = capsys.readouterr().out
    assert "anchor:" in out and "clean price" in out and "90%:" in out
