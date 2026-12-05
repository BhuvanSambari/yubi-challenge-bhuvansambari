"""Command-line entry point: ``bondval {run,value,simulate,stress,full}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.data import DataError, load_market

log = logging.getLogger("bondval")


def _simulate_to(seed: int, out: Path, scenario: str = "base", world: str = "standard") -> Path:
    # The simulator is the *data source*; it is imported only here, never by the engine.
    from simulator.market import MarketConfig, write_market

    write_market(MarketConfig(seed=seed, scenario=scenario, world=world), out)
    return out


def _dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def cmd_run(args) -> int:
    from bondval import report
    from bondval.pipeline import benchmark, evaluate

    t0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(args.data) if args.data else _simulate_to(args.seed, Path(tmp) / "world")
        md = load_market(data)
        r = evaluate(md, data, seed=args.model_seed)
        res, frames, engine = r["results"], r["frames"], r["engine"]
        bench = benchmark(engine)
        res["benchmark"] = bench
        day = int(engine.state.calendar[-1]) + 1
        st = engine.state
        alive = md.bonds.loc[(st.cft.maturity > day) & (st.cft.issue <= day), "isin"].to_numpy()
        val = engine.value(alive, np.full(len(alive), day))
        val.insert(1, "valuation_date", pd.to_datetime(val.pop("day"), unit="D").dt.date)
        val.round(4).to_csv(out / "valuations.csv", index=False)
        md.rejected.to_csv(out / "rejected_rows.csv", index=False)
        charts = [out / n for n in ("calibration.svg", "baseline_error.svg", "baseline_width.svg", "liquidity_error.svg", "liquidity_coverage.svg")]
        report.calibration_chart(res, charts[0])
        report.baseline_chart(res, charts[1], charts[2])
        report.liquidity_chart(res, charts[3], charts[4])
        if "daily" in frames:
            charts.append(out / "coverage_over_time.svg")
            report.coverage_time_chart(frames["daily"], charts[-1], "Coverage over the test window")
        res["timing_seconds"]["end_to_end"] = round(time.perf_counter() - t0, 2)
        _dump(res, out / "metrics.json")
        report.write_html(res, bench, charts, out / "report.html")
    _print_summary(res)
    return 0


def _print_summary(res: dict) -> None:
    m = res["model"]
    best = res["strongest_baseline"]
    b = res["baselines"][best]
    lines = [
        "",
        "=== Illiquid bond valuation: test-window results ===",
        f"test bond-day prints: {res['n_test']}   (train {res['n_train_a']}, calibration {res['n_calib']})",
        *(["model mode: anchor_only (too little history for LightGBM; conformal ranges still calibrated)"]
          if res.get("model_mode") == "anchor_only" else []),
        f"spread MAE  model {m['mae_bps']:.2f} bp   vs strongest baseline [{best}] {b['mae_bps']:.2f} bp",
        f"coverage    80% {m['coverage_80']:.3f}   90% {m['coverage_90']:.3f}   95% {m['coverage_95']:.3f}   99% {m['coverage_99']:.3f}",
        f"90% width   model {m['width_90_bps']:.1f} bp   vs baseline {b['width_90_bps']:.1f} bp",
    ]
    if "fair_value" in res:
        fv = res["fair_value"]
        lines.append(f"hidden true value: spread MAE {fv['mae_bps']:.2f} bp, price MAE {fv['price_mae']:.3f} per 100, 90% coverage {fv['coverage_90']:.3f}")
    lines.append("pass bars:")
    for p in res["pass_bars"]:
        lines.append(f"  [{'PASS' if p['pass'] else 'FAIL'}] {p['check']}: {p['value']} (bar {p['bar']})")
    bm = res.get("benchmark", {})
    if bm:
        lines.append(f"speed: {bm['batch_bonds_per_second']:.0f} bonds/s batch, single-bond p50 {bm['single_ms_p50']} ms, p99 {bm['single_ms_p99']} ms")
    lines.append(f"end-to-end: {res['timing_seconds'].get('end_to_end', res['timing_seconds']['total'])} s")
    print("\n".join(lines))


def cmd_value(args) -> int:
    from bondval.pipeline import evaluate

    data = Path(args.data)
    md = load_market(data)
    if args.isin not in set(md.bonds["isin"]):
        why = md.rejected.loc[(md.rejected["source"] == "bonds") & (md.rejected["key"] == args.isin), "reason"]
        print(f"cannot value {args.isin}: {why.iloc[0] if len(why) else 'ISIN not found in bonds.csv'}", file=sys.stderr)
        return 2
    day = None
    if args.date:
        parsed = pd.to_datetime(args.date, errors="coerce")
        if pd.isna(parsed):
            print(f"cannot value {args.isin}: --date {args.date!r} is not a date (use YYYY-MM-DD)", file=sys.stderr)
            return 2
        day = int(np.datetime64(parsed.date(), "D").astype(np.int64))
    bond = md.bonds.loc[md.bonds["isin"] == args.isin].iloc[0]
    first_curve = md.gov["date"].min()
    last = md.gov["date"].max() + pd.Timedelta(days=1)
    when = last if day is None else pd.to_datetime(day, unit="D")
    problem = (
        f"date precedes the first government curve ({first_curve.date()})" if when < first_curve
        else f"bond is not issued until {bond['issue_date'].date()}" if when < bond["issue_date"]
        else f"bond matured on {bond['maturity_date'].date()}" if when >= bond["maturity_date"]
        else None
    )
    if problem:
        print(f"cannot value {args.isin} on {when.date()}: {problem}", file=sys.stderr)
        return 2
    engine = evaluate(md, None, run_aci=False)["engine"]
    day = int(engine.state.calendar[-1]) + 1 if day is None else day
    v = engine.value(np.array([args.isin]), np.array([day])).iloc[0]
    kinds = {0: "own last trade + market move", 1: "issuer's latest trade, tenor-adjusted", 2: "rating x sector segment level"}
    print(f"{v['isin']}  {pd.to_datetime(day, unit='D').date()}  issuer {v['issuer_id']}  sector {v['sector']}")
    print(f"anchor: {kinds[int(v['anchor_kind'])]}; days since own trade: {v['days_since']}")
    print(f"spread {v['spread_bps']:.1f} bp  (90%: {v['spread_lo_90']:.1f} .. {v['spread_hi_90']:.1f})")
    print(f"clean price {v['clean_price']:.4f}  (90%: {v['price_lo_90']:.4f} .. {v['price_hi_90']:.4f};  99%: {v['price_lo_99']:.4f} .. {v['price_hi_99']:.4f})")
    print(f"flags: {v['flags'] or 'none'}")
    gap = day - int(engine.state.calendar[-1])
    if gap > 30:
        print(f"note: {gap} days after the last market data; no newer trades or curves are reflected", file=sys.stderr)
    return 0


def cmd_simulate(args) -> int:
    from simulator.market import MarketConfig, write_market

    counts = write_market(MarketConfig(seed=args.seed, scenario=args.scenario, world=args.world), Path(args.out))
    print(json.dumps(counts))
    return 0


def _scenario_eval(seed: int, scenario: str, world: str, tmp: Path) -> dict:
    from bondval.pipeline import evaluate

    data = _simulate_to(seed, tmp / f"{scenario}_{world}_{seed}", scenario, world)
    md = load_market(data)
    r = evaluate(md, data, seed=0)
    return r


def cmd_stress(args) -> int:
    from bondval import report
    from simulator.market import MarketConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in ("rate_shock", "sector_crash", "downgrade_wave", "liquidity_drought"):
            r = _scenario_eval(args.seed, sc, "standard", Path(tmp))
            res, daily = r["results"], r["frames"]["daily"]
            cal = r["engine"].state.calendar
            shock = int(cal[MarketConfig().shock_day])
            post = daily[daily["day"] >= shock]
            pre = daily[daily["day"] < shock]
            ps = post.sort_values("day")
            roll_s = ps["static"].rolling(5, min_periods=5).mean().to_numpy()
            roll_a = ps["aci"].rolling(5, min_periods=5).mean().to_numpy()
            worst_a = int(np.nanargmin(roll_a)) if np.isfinite(roll_a).any() else 0
            after = roll_a[worst_a:]
            rec = int(np.argmax(after >= 0.85)) if (after >= 0.85).any() else None
            summary.append({
                "scenario": sc,
                "mae_bps": round(res["model"]["mae_bps"], 2),
                "coverage_90_static": round(res["model"]["coverage_90"], 3),
                "coverage_90_aci": round(res["aci"]["coverage_90"], 3),
                "pre_shock_cov_static": round(float(pre["static"].mean()), 3) if len(pre) else None,
                "post_shock_cov_static": round(float(post["static"].mean()), 3),
                "post_shock_cov_aci": round(float(post["aci"].mean()), 3),
                "worst_5d_cov_static": round(float(np.nanmin(roll_s)), 3),
                "worst_5d_cov_aci": round(float(np.nanmin(roll_a)), 3),
                "aci_days_from_worst_back_to_85pct": rec,
            })
            report.coverage_time_chart(daily, out / f"stress_{sc}.svg", f"Stress: {sc.replace('_', ' ')}", shock)
    _dump(summary, out / "stress_summary.json")
    print(pd.DataFrame(summary).to_string(index=False))
    return 0


def cmd_full(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        runs = [(s, "base", "standard") for s in (101, 102, 103, 104, 105)]
        runs += [(201, "base", w) for w in ("regime_switch", "fat_tails", "wide_spreads")]
        for seed, sc, world in runs:
            res = _scenario_eval(seed, sc, world, Path(tmp))["results"]
            m, fv = res["model"], res.get("fair_value", {})
            best = res["strongest_baseline"]
            rows.append({
                "world": world, "seed": seed,
                "mae_bps": round(m["mae_bps"], 2), "best_baseline": best,
                "best_baseline_mae_bps": round(res["baselines"][best]["mae_bps"], 2),
                "dm_p": float(f"{res['significance'][best]['p_value']:.1e}"),
                "cov80": round(m["coverage_80"], 3), "cov90": round(m["coverage_90"], 3),
                "cov95": round(m["coverage_95"], 3), "cov99": round(m["coverage_99"], 3),
                "cov90_aci": round(res["aci"]["coverage_90"], 3),
                "worst_group_cov90": round(min(r["coverage_90"] for r in res["by_liquidity"]), 3),
                "fair_mae_bps": round(fv.get("mae_bps", float("nan")), 2),
                "fair_price_mae": round(fv.get("price_mae", float("nan")), 3),
                "bars_passed": f"{sum(p['pass'] for p in res['pass_bars'])}/{len(res['pass_bars'])}",
            })
            print(rows[-1], flush=True)
    _dump(rows, out / "full_summary.json")
    df = pd.DataFrame(rows)
    (out / "full_summary.md").write_text(_markdown_table(df))
    print(df.to_string(index=False))
    return 0


def cmd_benchmark(args) -> int:
    """Our design vs common alternatives on several unseen worlds; mean over worlds + per world."""
    from bondval.benchmark import run_benchmark

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = [(2026, "standard", "data/sample")] + [(s, "standard", None) for s in (101, 102, 103)]
    worlds += [(201, "regime_switch", None), (201, "fat_tails", None)]
    pts, rngs = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for seed, world, path in worlds:
            data = Path(path) if path else _simulate_to(seed, Path(tmp) / f"{world}_{seed}", "base", world)
            r = run_benchmark(load_market(data))
            tag = {"world": world, "seed": seed}
            pts += [{**tag, **row} for row in r["points"]]
            rngs += [{**tag, **row} for row in r["ranges"]]
            print(f"{world} {seed}: n_test={r['n_test']}", flush=True)
    P, R = pd.DataFrame(pts), pd.DataFrame(rngs)
    _dump({"points": pts, "ranges": rngs}, out / "benchmark.json")
    porder = list(dict.fromkeys(P["method"]))
    rorder = list(dict.fromkeys(R["method"]))
    pm = P.groupby("method", sort=False).agg(
        mae_bps=("mae_bps", "mean"), rmse_bps=("rmse_bps", "mean"), bias_bps=("bias_bps", "mean"),
        stale_mae=("stale_mae", "mean"),
        worlds_ours_better_p05=("dm_p_vs_ours", lambda s: int(((s < 0.05) & P.loc[s.index, "ours_better"]).sum())),
    ).loc[porder].round(2).reset_index()
    pm["worlds_ours_better_p05"] = pm["worlds_ours_better_p05"].astype(object)
    pm.loc[pm["method"] == "ours", "worlds_ours_better_p05"] = "-"
    cols = ["cov90", "worst_group_cov90", "group_gap90", "width90", "iscore90", "cov80", "cov95", "iscore80",
            "iscore95", "width_err_spearman"]
    rm = R.groupby("method", sort=False)[cols].mean().loc[rorder].round(3).reset_index()
    rm["worst_group_cov90_min"] = R.groupby("method", sort=False)["worst_group_cov90"].min().loc[rorder].round(3).values
    md = [
        "# Benchmark: our design vs alternatives",
        "",
        f"Mean over {len(worlds)} worlds never used in development (seed 2026 sample, seeds 101-103, "
        "regime-switch and fat-tail worlds). Same splits, same calibration window, same test window for every method.",
        "",
        "## Point estimate (spread, bp; lower is better)",
        "",
        "`worlds_ours_better_p05` = worlds where ours has lower error with Diebold-Mariano p < 0.05.",
        "",
        _markdown_table(pm),
        "## Confidence ranges (all around the same point estimate)",
        "",
        "Targets: cov80 = 0.80, cov90 = 0.90, cov95 = 0.95. `worst_group_cov90` = lowest coverage across "
        "liquidity groups (mean over worlds; `_min` = worst world). `iscore` = Winkler interval score (lower is better).",
        "",
        _markdown_table(rm),
        "## Per world",
        "",
        _markdown_table(P[["world", "seed", "method", "mae_bps", "bias_bps"]].round(2)),
        _markdown_table(R[["world", "seed", "method", "cov90", "worst_group_cov90", "width90", "iscore90"]].round(3)),
    ]
    (out / "benchmark.md").write_text("\n".join(md))
    print(pm.to_string(index=False))
    print(rm.to_string(index=False))
    return 0


def _markdown_table(df: pd.DataFrame) -> str:
    """Plain markdown table (pandas.to_markdown needs the optional `tabulate` package)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="bondval", description="Illiquid bond valuation with calibrated confidence ranges")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="fit on history, evaluate on the test window, write reports")
    src = r.add_mutually_exclusive_group()
    src.add_argument("--data", help="directory with bonds.csv, trades.csv, gov_curve.csv, ratings.csv")
    src.add_argument("--seed", type=int, help="simulate a fresh market with this seed instead of reading --data")
    r.add_argument("--out", default="reports")
    r.add_argument("--model-seed", type=int, default=0)
    v = sub.add_parser("value", help="value one bond and explain the estimate")
    v.add_argument("--data", required=True)
    v.add_argument("--isin", required=True)
    v.add_argument("--date", help="YYYY-MM-DD (default: day after the last data date)")
    s = sub.add_parser("simulate", help="write a synthetic market to a directory")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--scenario", default="base")
    s.add_argument("--world", default="standard")
    s.add_argument("--out", required=True)
    st = sub.add_parser("stress", help="four stress scenarios: static vs adaptive conformal")
    st.add_argument("--seed", type=int, default=301)
    st.add_argument("--out", default="reports/stress")
    bm = sub.add_parser("benchmark", help="our design vs alternative algorithms on unseen worlds")
    bm.add_argument("--out", default="reports/benchmark")
    f = sub.add_parser("full", help="multi-seed + sealed worlds summary")
    f.add_argument("--out", default="reports/full")
    args = p.parse_args(argv)
    if args.cmd == "run" and not args.data and args.seed is None:
        args.data = "data/sample"
    try:
        return {"run": cmd_run, "value": cmd_value, "simulate": cmd_simulate, "stress": cmd_stress, "full": cmd_full, "benchmark": cmd_benchmark}[args.cmd](args)
    except DataError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
