"""Charts (PNG) and a self-contained HTML report."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MODEL, BASE, ACI, GRID = "#1f2933", "#2f6fdf", "#b0b7c3", "#e07b39", "#e4e7eb"


def _style(ax, title):
    ax.set_title(title, fontsize=11, loc="left", color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def calibration_chart(res: dict, path: Path) -> None:
    cc = pd.DataFrame(res["calibration_curve"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=130)
    ax.plot([0, 1], [0, 1], color=BASE, linestyle="--", label="perfect calibration")
    ax.plot(cc["nominal"], cc["empirical"], marker="o", color=MODEL, label="model (test trades)")
    if "fair_value" in res:
        fv = res["fair_value"]
        pts = [(lv / 100, fv[f"coverage_{lv}"]) for lv in (50, 80, 90, 95, 99)]
        ax.plot(*zip(*pts, strict=True), marker="s", color=ACI, linestyle=":", label="model vs hidden true value")
    ax.set_xlabel("promised coverage")
    ax.set_ylabel("observed coverage")
    _style(ax, "Calibration: promised vs observed")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def liquidity_chart(res: dict, path: Path) -> None:
    g = pd.DataFrame(res["by_liquidity"])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=130)
    x = np.arange(len(g))
    axes[0].bar(x, g["mae_bps"], color=MODEL)
    axes[0].set_xticks(x, g["group"])
    axes[0].set_ylabel("mean absolute error (bp)")
    _style(axes[0], "Error grows with staleness")
    axes[1].bar(x, g["coverage_90"], color=MODEL)
    axes[1].axhline(0.9, color=INK, linestyle="--", linewidth=1)
    axes[1].set_ylim(0.6, 1.0)
    axes[1].set_xticks(x, g["group"])
    axes[1].set_ylabel("coverage of 90% range")
    _style(axes[1], "90% range coverage per liquidity group")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def baseline_chart(res: dict, path: Path) -> None:
    names = ["model", *res["baselines"].keys()]
    mae = [res["model"]["mae_bps"], *[v["mae_bps"] for v in res["baselines"].values()]]
    width = [res["model"]["width_90_bps"], *[v["width_90_bps"] for v in res["baselines"].values()]]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=130)
    colors = [MODEL] + [BASE] * (len(names) - 1)
    axes[0].barh(names[::-1], mae[::-1], color=colors[::-1])
    axes[0].set_xlabel("mean absolute error (bp)")
    _style(axes[0], "Point error vs baselines")
    axes[1].barh(names[::-1], width[::-1], color=colors[::-1])
    axes[1].set_xlabel("average width of 90% range (bp)")
    _style(axes[1], "Range width at equal (90%) coverage")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def coverage_time_chart(daily: pd.DataFrame, path: Path, title: str, shock_day: int | None = None) -> None:
    d = daily.sort_values("day")
    x = pd.to_datetime(d["day"], unit="D")
    fig, ax = plt.subplots(figsize=(8.4, 3.2), dpi=130)
    ax.plot(x, d["static"].rolling(10, min_periods=3).mean(), color=BASE, label="static conformal")
    ax.plot(x, d["aci"].rolling(10, min_periods=3).mean(), color=ACI, label="adaptive conformal (ACI)")
    ax.axhline(0.9, color=INK, linestyle="--", linewidth=1)
    if shock_day is not None:
        ax.axvline(pd.to_datetime(shock_day, unit="D"), color="#c0392b", linewidth=1, label="shock")
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("90% coverage, 10-day rolling")
    _style(ax, title)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _img(path: Path) -> str:
    return f'<img alt="{path.stem}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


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
    groups = _table(res["by_liquidity"], ["group", "n", "mae_bps", "coverage_80", "coverage_90", "coverage_95", "width_90_bps"], {"mae_bps": "{:.2f}", "width_90_bps": "{:.1f}"})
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
        "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1f2933;}"
        "h1{font-size:22px}h2{font-size:17px;margin-top:28px}table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}"
        "th,td{border-bottom:1px solid #e4e7eb;padding:6px 8px;text-align:right}th:first-child,td:first-child{text-align:left}"
        "img{max-width:100%;margin:8px 0}code{background:#f3f4f6;padding:1px 4px}"
    )
    body = (
        f"<h1>{html.escape(title)}</h1>"
        f"<p>Test targets: {res['n_test']:,} bond-day trade prints after the calibration window "
        f"({res['n_train_a']:,} training, {res['n_calib']:,} calibration). Strongest baseline: <b>{res['strongest_baseline']}</b>.</p>"
        "<h2>Pre-registered pass bars</h2>" + passes
        + "<h2>Model vs baselines (test trades)</h2>" + _table(rows, cols, fmt)
        + "<h2>By liquidity group</h2>" + groups
        + fv_html
        + "<h2>Charts</h2>" + "".join(_img(c) for c in charts)
        + "<h2>Speed</h2>" + _table([bench], list(bench.keys()))
        + "<h2>Raw metrics</h2><pre>" + html.escape(json.dumps(res, indent=1, default=str)[:20000]) + "</pre>"
    )
    path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{css}</style></head><body>{body}</body></html>")
