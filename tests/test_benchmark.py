"""The head-to-head benchmark runs end to end and its basic claims hold on a fresh world."""

import pytest

from bondval.benchmark import run_benchmark


@pytest.mark.slow
def test_benchmark_compares_all_methods(small_md):
    r = run_benchmark(small_md)
    pts = {row["method"]: row for row in r["points"]}
    rng = {row["method"]: row for row in r["ranges"]}
    assert set(pts) == {"anchor_only", "ridge_residual", "lgbm_direct_level", "lgbm_residual_A", "ours_no_online", "ours"}
    assert set(rng) == {"gaussian", "gaussian_hetero", "conformal_abs", "conformal_norm", "cqr",
                        "mondrian_norm_sym", "ours"}
    # the learned correction must beat the rule-based anchor it starts from
    assert pts["ours"]["mae_bps"] < pts["anchor_only"]["mae_bps"]
    # every conformal method is calibrated on average; ranges are well-formed
    for name in ("conformal_abs", "conformal_norm", "cqr", "ours"):
        assert 0.84 <= rng[name]["cov90"] <= 0.96, name
        assert rng[name]["width80"] < rng[name]["width90"] < rng[name]["width95"], name
