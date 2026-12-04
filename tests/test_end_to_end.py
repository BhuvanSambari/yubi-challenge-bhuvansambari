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
