"""Charts (SVG, no plotting dependency) and a self-contained HTML report."""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

from bondval.svgchart import bar_chart, barh_chart, line_chart

MODEL, BASE, ACI, INK = "#2f6fdf", "#9aa3b2", "#e07b39", "#1f2933"


def calibration_chart(res: dict, path: Path) -> None:
    cc = pd.DataFrame(res["calibration_curve"])
    series = [
        {"label": "perfect calibration", "x": [0, 1], "y": [0, 1], "color": BASE, "dash": "5 4"},
        {"label": "model vs next trade (test)", "x": list(cc["nominal"]), "y": list(cc["empirical"]), "color": MODEL, "marker": True},
    ]
    if "fair_value" in res:
        fv = res["fair_value"]
        lv = [50, 80, 90, 95, 99]
        series.append({"label": "model vs hidden true value", "x": [v / 100 for v in lv], "y": [fv[f"coverage_{v}"] for v in lv],
                       "color": ACI, "dash": "2 3", "marker": True})
    path.write_text(line_chart(series, "Calibration: promised vs observed coverage", "promised coverage", "observed coverage",
                               ylim=(0, 1), xlim=(0, 1)))


def liquidity_chart(res: dict, path_mae: Path, path_cov: Path) -> None:
    g = pd.DataFrame(res["by_liquidity"])
    labels = [f"{a} (n={n})" for a, n in zip(g["group"], g["n"], strict=True)]
    path_mae.write_text(bar_chart(labels, list(g["mae_bps"]), "Spread error by liquidity group", "mean absolute error (bp)"))
    path_cov.write_text(bar_chart(labels, list(g["coverage_90"]), "Coverage of the 90% range by liquidity group",
                                  "observed coverage", ylim=(0.5, 1.0), hline=0.9, value_fmt="{:.3f}"))


def baseline_chart(res: dict, path_mae: Path, path_width: Path) -> None:
    names = ["model", *res["baselines"].keys()]
    mae = [res["model"]["mae_bps"], *[v["mae_bps"] for v in res["baselines"].values()]]
    width = [res["model"]["width_90_bps"], *[v["width_90_bps"] for v in res["baselines"].values()]]
    colors = [MODEL] + [BASE] * (len(names) - 1)
    path_mae.write_text(barh_chart(names, mae, "Spread error: model vs baselines (test)", "mean absolute error (bp)", colors, "{:.2f}"))
    path_width.write_text(barh_chart(names, width, "Width of the 90% range at the same 90% target", "average width (bp)", colors))


def coverage_time_chart(daily: pd.DataFrame, path: Path, title: str, shock_day: int | None = None) -> None:
    d = daily.sort_values("day").reset_index(drop=True)
    x = list(d["day"])
    roll_s = list(d["static"].rolling(10, min_periods=3).mean())
    roll_a = list(d["aci"].rolling(10, min_periods=3).mean())
    ticks = x[:: max(1, len(x) // 5)]
    labels = [str(pd.to_datetime(t, unit="D").date()) for t in ticks]
    path.write_text(line_chart(
        [{"label": "static conformal", "x": x, "y": roll_s, "color": BASE},
         {"label": "adaptive conformal (ACI)", "x": x, "y": roll_a, "color": ACI}],
        title, "", "90% coverage, 10-day rolling", ylim=(0.4, 1.0), hline=0.9, vline=shock_day,
        xticks=ticks, xticklabels=labels, legend_at=(80, 250)))


def _table(rows: list[dict], cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = ""
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = fmt.get(c, "{:.3f}").format(v)
            cells.append(f"<td>{html.escape(str(v))}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_html(res: dict, bench: dict, charts: list[Path], path: Path, title: str = "Illiquid bond valuation report") -> None:
    m = res["model"]
    rows = [{"method": "model", **m}] + [{"method": k, **v} for k, v in res["baselines"].items()]
    cols = ["method", "mae_bps", "rmse_bps", "bias_bps", "coverage_80", "coverage_90", "coverage_95", "coverage_99", "width_90_bps", "interval_score_90"]
    fmt = {c: "{:.2f}" for c in cols if c.endswith("bps") or c.startswith("interval")}
    passes = _table(res["pass_bars"], ["check", "value", "bar", "pass"])
    groups = _table(res["by_liquidity"], ["group", "n", "mae_bps", "coverage_80", "coverage_90", "coverage_95", "width_90_bps"],
                    {"mae_bps": "{:.2f}", "width_90_bps": "{:.1f}"})
    fv = res.get("fair_value")
    fv_html = ""
    if fv:
        fv_html = (
            "<h2>Against the hidden true value (simulation only)</h2>"
            f"<p>{fv['n']:,} bond-days. Spread MAE {fv['mae_bps']:.2f} bp; clean-price MAE {fv['price_mae']:.3f} per 100 face. "
            f"Coverage of the true value: 80% range {fv['coverage_80']:.3f}, 90% range {fv['coverage_90']:.3f}, 99% range {fv['coverage_99']:.3f}. "
            f"Baseline spread MAE: {', '.join(f'{k} {v:.2f}' for k, v in fv['baseline_mae_bps'].items())}.</p>"
        )
    css = (
        "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1f2933;background:#fff}"
        "h1{font-size:22px}h2{font-size:17px;margin-top:28px}table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}"
        "th,td{border-bottom:1px solid #e4e7eb;padding:6px 8px;text-align:right}th:first-child,td:first-child{text-align:left}"
        "svg{max-width:100%;height:auto;margin:8px 0;display:block}.wrap{overflow-x:auto}"
    )
    body = (
        f"<h1>{html.escape(title)}</h1>"
        f"<p>Test targets: {res['n_test']:,} bond-day trade prints after the calibration window "
        f"({res['n_train_a']:,} training, {res['n_calib']:,} calibration). Strongest baseline: <b>{res['strongest_baseline']}</b>.</p>"
        "<h2>Pre-registered pass bars</h2>" + passes
        + "<h2>Model vs baselines (test trades)</h2><div class='wrap'>" + _table(rows, cols, fmt) + "</div>"
        + "<h2>By liquidity group</h2><div class='wrap'>" + groups + "</div>"
        + fv_html
        + "<h2>Charts</h2>" + "".join(c.read_text() for c in charts)
        + "<h2>Speed</h2><div class='wrap'>" + _table([bench], list(bench.keys())) + "</div>"
        + "<h2>Raw metrics</h2><pre>" + html.escape(json.dumps(res, indent=1, default=str)[:20000]) + "</pre>"
    )
    path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                    f"<title>{html.escape(title)}</title><style>{css}</style></head><body>{body}</body></html>")
