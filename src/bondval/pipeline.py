"""End-to-end fit, valuation and evaluation."""

from __future__ import annotations

import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.baselines import BASELINES
from bondval.conformal import LEVELS, AdaptiveConformal, MondrianConformal, intervals
from bondval.data import DataError, MarketData
from bondval.features import LIQUIDITY_GROUPS, MarketState, liquidity_group
from bondval.metrics import crps_from_quantiles, interval_metrics, point_metrics
from bondval.model import ValuationModel
from bondval.online import OnlineBias, OnlineScale
from bondval.stats import day_bootstrap_ci, diebold_mariano

CONFIG = Path(__file__).resolve().parents[2] / "config" / "evaluation.toml"
ACI_PER_GROUP = False  # per-group trackers tested on dev worlds: worse worst-5-day coverage, so off
CAL_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
TAU_GRID = tuple(np.round(np.arange(0.05, 0.96, 0.05), 2))


def load_protocol(path: Path = CONFIG) -> dict:
    defaults = {
        "split": {"warmup": 0.10, "train_a_end": 0.55, "train_b_end": 0.68, "calib_end": 0.78, "holdout_issuer_frac": 0.15},
        "pass_bars": {},
    }
    if path.exists():
        with open(path, "rb") as fh:
            cfg = tomllib.load(fh)
        for k in defaults:
            defaults[k].update(cfg.get(k, {}))
    return defaults


@dataclass
class Engine:
    """A fitted valuation system: market state + models + calibrated conformal layer."""

    state: MarketState
    model: ValuationModel
    conformal: MondrianConformal
    adaptive: object | None = None  # AdaptiveConformal after the test window (live-use ranges)
    bias: OnlineBias | None = None  # online correction from realised out-of-sample prints
    scale: OnlineScale | None = None  # volatility multiplier of sigma from realised out-of-sample errors

    def point(self, f: pd.DataFrame) -> np.ndarray:
        mu = self.model.predict_point(f)
        return mu if self.bias is None else mu + self.bias.correction(f["day"].to_numpy())

    def sigma(self, f: pd.DataFrame) -> np.ndarray:
        s = self.model.predict_sigma(f)
        return s if self.scale is None else s * self.scale.factor(f["day"].to_numpy())

    def value(self, isins, days, levels=LEVELS) -> pd.DataFrame:
        f = self.state.features(np.asarray(isins), np.asarray(days, dtype=np.int64))
        mu = self.point(f)
        sig = self.sigma(f)
        lq, hq = self.conformal.tail_quantiles(f["liq_group"].to_numpy(), levels)
        lo, hi = intervals(mu, sig, lq, hq)
        cft, b, d = self.state.cft, f["b"].to_numpy(), f["day"].to_numpy()
        tau = np.maximum(f["tau"].to_numpy(), 1e-6)
        gov = self.state.curves.yield_at(d, tau)
        out = f[["isin", "day", "issuer_id", "sector", "notch", "tau", "liq_group", "anchor_kind", "days_since"]].copy()
        out["spread_bps"] = mu
        out["sigma_bps"] = sig
        out["clean_price"] = cft.clean_price(b, d, gov + mu / 1e4)
        out["dv01"] = cft.modified_duration(b, d, gov + mu / 1e4) * cft.dirty_price(b, d, gov + mu / 1e4) / 1e4
        for j, lev in enumerate(levels):
            k = int(round(lev * 100))
            out[f"spread_lo_{k}"] = lo[:, j]
            out[f"spread_hi_{k}"] = hi[:, j]
            out[f"price_lo_{k}"] = cft.clean_price(b, d, gov + hi[:, j] / 1e4)  # higher spread -> lower price
            out[f"price_hi_{k}"] = cft.clean_price(b, d, gov + lo[:, j] / 1e4)
        if self.adaptive is not None and tuple(levels) == tuple(LEVELS):
            # adaptive (ACI-tuned) ranges: same point, levels re-tuned on the most recent outcomes
            alq, ahq = self.adaptive.live_tail_quantiles(f["liq_group"].to_numpy())
            alo, ahi = intervals(mu, sig, alq, ahq)
            for j, lev in enumerate(levels):
                k = int(round(lev * 100))
                out[f"spread_lo_{k}_adaptive"] = alo[:, j]
                out[f"spread_hi_{k}_adaptive"] = ahi[:, j]
                out[f"price_lo_{k}_adaptive"] = cft.clean_price(b, d, gov + ahi[:, j] / 1e4)
                out[f"price_hi_{k}_adaptive"] = cft.clean_price(b, d, gov + alo[:, j] / 1e4)
        out["flags"] = self._flags(f)
        return out

    def _flags(self, f: pd.DataFrame) -> list[str]:
        flags = []
        for r in f.itertuples(index=False):
            fl = []
            if r.has_own == 0:
                fl.append("no_own_trades")
            elif r.days_since > 120:
                fl.append("stale")
            if np.isnan(r.days_since_issuer) and r.has_own == 0:
                fl.append("no_issuer_trades")
            if r.tau < 0.25:
                fl.append("near_maturity")
            if np.isnan(r.notch):
                fl.append("unrated")
            if r.anchor > 1500:
                fl.append("distressed_check")
            flags.append(";".join(fl))
        return flags


def split_days(calendar: np.ndarray, split: dict) -> dict:
    n = len(calendar)

    def at(frac: float) -> int:
        return int(calendar[min(int(frac * n), n - 1)])

    return {
        "warm": at(split["warmup"]),
        "a_end": at(split["train_a_end"]),
        "b_end": at(split["train_b_end"]),
        "c_end": at(split["calib_end"]),
        "end": int(calendar[-1]) + 1,
    }


def fit_engine(md: MarketData, split: dict, seed: int = 0):
    """Fit everything on data before the test window. Returns engine + labelled targets."""
    cal = pd.to_datetime(pd.Series(sorted(md.gov["date"].unique()))).values.astype("datetime64[D]").astype(np.int64)
    sd = split_days(cal, split)
    state = MarketState.build(md, fit_end_day=sd["b_end"])
    tg = state.targets()
    rng = np.random.default_rng(seed)
    issuers = np.array(sorted(md.bonds["issuer_id"].unique()))
    holdout = set(rng.choice(issuers, int(round(split["holdout_issuer_frac"] * len(issuers))), replace=False))
    tg["holdout_issuer"] = tg["issuer_id"].isin(holdout)
    d = tg["day"].to_numpy()
    tg["split"] = np.select(
        [d < sd["warm"], d < sd["a_end"], d < sd["b_end"], d < sd["c_end"]], ["warmup", "train_a", "train_b", "calib"], "test"
    )
    seen = ~tg["holdout_issuer"]
    train_a = tg[(tg["split"] == "train_a") & seen]
    train_b = tg[(tg["split"] == "train_b") & seen]
    calib = tg[(tg["split"] == "calib") & seen]
    if len(calib) < 20:
        raise DataError(f"only {len(calib)} calibration-window trades (need 20); supply a longer or larger market history")
    model = ValuationModel(seed=seed).fit(train_a, train_b)
    raw_c, sig_c = model.predict_point(calib), model.predict_sigma(calib)
    # bias correction inside the calibration window uses only earlier calibration prints
    bias = OnlineBias().fit(calib["day"].to_numpy(), calib["target_spread"].to_numpy() - raw_c)
    mu_c = raw_c + bias.correction(calib["day"].to_numpy())
    # volatility multiplier inside the calibration window, again from strictly earlier calibration days
    z_c = (calib["target_spread"].to_numpy() - mu_c) / sig_c
    scale = OnlineScale().fit(calib["day"].to_numpy(), z_c)
    scores_c = z_c / scale.factor(calib["day"].to_numpy())
    conf = MondrianConformal().fit(scores_c, calib["liq_group"].to_numpy())
    engine = Engine(state=state, model=model, conformal=conf, bias=bias, scale=scale)
    return engine, tg, sd, {"scores": scores_c, "groups": calib["liq_group"].to_numpy(), "calib": calib, "z": z_c}


def _group_table(df: pd.DataFrame, y, mu, lo, hi, key: str) -> list[dict]:
    rows = []
    for g, idx in df.groupby(key).indices.items():
        name = LIQUIDITY_GROUPS[int(g)] if key == "liq_group" else str(g)
        pm = point_metrics(y[idx], mu[idx])
        im = interval_metrics(y[idx], mu[idx], lo[idx], hi[idx], LEVELS)
        rows.append({"group": name, **pm, **{k: v for k, v in im.items() if k.startswith(("coverage", "width"))}})
    return rows


def evaluate(md: MarketData, data_dir: Path | None = None, seed: int = 0, protocol: dict | None = None, run_aci: bool = True) -> dict:
    t0 = time.perf_counter()
    protocol = protocol or load_protocol()
    engine, tg, sd, cal = fit_engine(md, protocol["split"], seed=seed)
    t_fit = time.perf_counter() - t0
    test = tg[tg["split"] == "test"].reset_index(drop=True)
    if len(test) < 50:
        raise DataError(f"only {len(test)} test-window trades to evaluate on (need 50); supply a longer history")
    y = test["target_spread"].to_numpy()
    m = engine.model
    calib = cal["calib"]
    raw_t, sig_raw = m.predict_point(test), m.predict_sigma(test)
    # streaming: each test day is corrected with prints from strictly earlier days (calibration + test)
    engine.bias = OnlineBias().fit(
        np.concatenate([calib["day"].to_numpy(), test["day"].to_numpy()]),
        np.concatenate([calib["target_spread"].to_numpy() - m.predict_point(calib), y - raw_t]),
    )
    mu = raw_t + engine.bias.correction(test["day"].to_numpy())
    # volatility multiplier: standardised errors of strictly earlier days (calibration + test)
    engine.scale = OnlineScale().fit(
        np.concatenate([calib["day"].to_numpy(), test["day"].to_numpy()]), np.concatenate([cal["z"], (y - mu) / sig_raw])
    )
    sig = sig_raw * engine.scale.factor(test["day"].to_numpy())
    groups = test["liq_group"].to_numpy()
    lq, hq = engine.conformal.tail_quantiles(groups, LEVELS)
    lo, hi = intervals(mu, sig, lq, hq)

    res: dict = {"seed": seed, "model_mode": m.mode, "n_train_a": int((tg["split"] == "train_a").sum()), "n_calib": int(len(cal["calib"])), "n_test": int(len(test))}
    res["model"] = {**point_metrics(y, mu), **interval_metrics(y, mu, lo, hi, LEVELS)}
    qs = {t: mu + engine.conformal.quantile(groups, t) * sig for t in TAU_GRID}
    res["model"]["crps_bps"] = crps_from_quantiles(y, qs)
    clq, chq = engine.conformal.tail_quantiles(groups, CAL_LEVELS)
    clo, chi = intervals(mu, sig, clq, chq)
    res["calibration_curve"] = [
        {"nominal": lev, "empirical": float(np.mean((y >= clo[:, j]) & (y <= chi[:, j])))} for j, lev in enumerate(CAL_LEVELS)
    ]
    res["by_liquidity"] = _group_table(test, y, mu, lo, hi, "liq_group")
    res["by_issuer_seen"] = _group_table(test.assign(seen=np.where(test["holdout_issuer"], "unseen_issuer", "seen_issuer")), y, mu, lo, hi, "seen")

    # baselines, each with its own (unnormalised) Mondrian conformal ranges for a fair width comparison
    calib = cal["calib"]
    res["baselines"] = {}
    base_pred = {}
    for name, fn in BASELINES.items():
        bc, bt = fn(calib), fn(test)
        okc = np.isfinite(bc)
        bconf = MondrianConformal().fit(calib["target_spread"].to_numpy()[okc] - bc[okc], calib["liq_group"].to_numpy()[okc])
        blq, bhq = bconf.tail_quantiles(groups, LEVELS)
        blo, bhi = intervals(bt, np.ones(len(bt)), blq, bhq)
        base_pred[name] = bt
        res["baselines"][name] = {**point_metrics(y, bt), **interval_metrics(y, bt, blo, bhi, LEVELS)}
    best = min(res["baselines"], key=lambda k: res["baselines"][k]["mae_bps"])
    days = test["day"].to_numpy()
    res["strongest_baseline"] = best
    res["significance"] = {
        name: diebold_mariano(np.abs(mu - y), np.abs(bp - y), days) for name, bp in base_pred.items()
    }
    res["bootstrap"] = {
        "coverage_90_ci": day_bootstrap_ci(((y >= lo[:, 2]) & (y <= hi[:, 2])).astype(float), days, seed=seed),
        "mae_ci": day_bootstrap_ci(np.abs(mu - y), days, seed=seed),
        "mae_improvement_vs_best_ci": day_bootstrap_ci(np.abs(base_pred[best] - y) - np.abs(mu - y), days, seed=seed),
    }
    stale = groups >= 2
    if stale.sum() > 30:
        res["significance_stale_bonds"] = diebold_mariano(np.abs(mu - y)[stale], np.abs(base_pred[best] - y)[stale], days[stale])
    res["feature_importance"] = engine.model.feature_importance().round(1).to_dict()

    frames = {"test": test.assign(mu=mu, sigma=sig, lo90=lo[:, 2], hi90=hi[:, 2], lo99=lo[:, 4], hi99=hi[:, 4])}
    if run_aci:
        aci = AdaptiveConformal(per_group=ACI_PER_GROUP)
        alo, ahi, hist = aci.run(days, y, mu, sig, groups, cal["scores"], cal["groups"])
        engine.adaptive = aci
        frames["test"] = frames["test"].assign(lo90_aci=alo[:, 2], hi90_aci=ahi[:, 2])
        cov_static = ((y >= lo[:, 2]) & (y <= hi[:, 2])).astype(float)
        cov_aci = ((y >= alo[:, 2]) & (y <= ahi[:, 2])).astype(float)
        res["aci"] = {**{f"coverage_{int(lev*100)}": float(np.mean((y >= alo[:, j]) & (y <= ahi[:, j]))) for j, lev in enumerate(LEVELS)},
                      "width_90_bps": float(np.mean(ahi[:, 2] - alo[:, 2]))}
        frames["daily"] = (
            pd.DataFrame({"day": days, "static": cov_static, "aci": cov_aci, "w_static": hi[:, 2] - lo[:, 2], "w_aci": ahi[:, 2] - alo[:, 2]})
            .groupby("day").mean().reset_index()
        )

    # hidden fair value (simulation only): every alive bond on test snapshot days
    truth_path = Path(data_dir) / "truth" / "fair_values.csv" if data_dir else None
    if truth_path is not None and truth_path.exists():
        fv = pd.read_csv(truth_path)
        fv["day"] = pd.to_datetime(fv["date"]).values.astype("datetime64[D]").astype(np.int64)
        fv = fv[(fv["day"] >= sd["c_end"]) & fv["isin"].isin(md.bonds["isin"])]
        val = engine.value(fv["isin"].to_numpy(), fv["day"].to_numpy())
        ys, yp = fv["true_spread_bps"].to_numpy(), fv["true_clean_price"].to_numpy()
        slo = np.stack([val[f"spread_lo_{int(round(lev*100))}"] for lev in LEVELS], axis=1)
        shi = np.stack([val[f"spread_hi_{int(round(lev*100))}"] for lev in LEVELS], axis=1)
        res["fair_value"] = {
            "n": int(len(fv)),
            **point_metrics(ys, val["spread_bps"].to_numpy()),
            "price_mae": float(np.mean(np.abs(val["clean_price"].to_numpy() - yp))),
            "price_rmse": float(np.sqrt(np.mean((val["clean_price"].to_numpy() - yp) ** 2))),
            **{f"coverage_{int(round(lev*100))}": float(np.mean((ys >= slo[:, j]) & (ys <= shi[:, j]))) for j, lev in enumerate(LEVELS)},
        }
        fb = {}
        for name, fn in BASELINES.items():
            f = engine.state.features(fv["isin"].to_numpy(), fv["day"].to_numpy())
            fb[name] = point_metrics(ys, fn(f))["mae_bps"]
        res["fair_value"]["baseline_mae_bps"] = fb
        res["fair_value"]["by_liquidity"] = [
            {"group": LIQUIDITY_GROUPS[int(g)], "n": int(len(i)), "mae_bps": float(np.mean(np.abs(val["spread_bps"].to_numpy()[i] - ys[i]))),
             "coverage_90": float(np.mean((ys[i] >= slo[i, 2]) & (ys[i] <= shi[i, 2])))}
            for g, i in pd.Series(liquidity_group(val["days_since"].to_numpy())).groupby(liquidity_group(val["days_since"].to_numpy())).indices.items()
        ]

    res["data_quality"] = {
        "trades_input": int(len(md.trades) + (md.rejected["source"] == "trades").sum()),
        "rejected_rows": md.rejected.groupby(["source", "reason"]).size().rename("n").reset_index().to_dict("records"),
        "screen": engine.state.trades["status"].value_counts().to_dict(),
        "notes": md.notes,
    }
    tt_path = Path(data_dir) / "truth" / "trade_truth.csv" if data_dir else None
    if tt_path is not None and tt_path.exists():  # simulation only: score the bad-print screen
        tt = pd.read_csv(tt_path, usecols=["trade_id", "is_fat_finger"], dtype={"trade_id": str})
        st = engine.state.trades.assign(trade_id=engine.state.trades["trade_id"].astype(str))
        st = st.merge(tt, on="trade_id", how="inner")  # ids compared as text: real ids are often "NSE-..."
        flagged = st["status"].isin(["quarantined", "rejected_implausible"])
        bad = st["is_fat_finger"].astype(bool)
        res["data_quality"]["screen_vs_truth"] = {
            "bad_prints": int(bad.sum()), "caught": int((flagged & bad).sum()),
            "false_alarms": int((flagged & ~bad).sum()), "clean_prints": int((~bad).sum()),
        }
    res["timing_seconds"] = {"fit": round(t_fit, 2), "total": round(time.perf_counter() - t0, 2)}
    res["pass_bars"] = check_pass_bars(res, protocol.get("pass_bars", {}))
    return {"results": res, "frames": frames, "engine": engine, "split_days": sd}


def check_pass_bars(res: dict, bars: dict) -> list[dict]:
    out = []

    def add(name, value, ok, bar):
        out.append({"check": name, "value": value, "bar": bar, "pass": bool(ok)})

    cov = res["model"]["coverage_90"]
    if "coverage_90_min" in bars:
        add("coverage_90 in band", round(cov, 4), bars["coverage_90_min"] <= cov <= bars["coverage_90_max"],
            f"[{bars['coverage_90_min']}, {bars['coverage_90_max']}]")
    if "worst_group_coverage_90_min" in bars:
        worst = min(r["coverage_90"] for r in res["by_liquidity"])
        add("worst liquidity group coverage_90", round(worst, 4), worst >= bars["worst_group_coverage_90_min"], f">= {bars['worst_group_coverage_90_min']}")
    if "max_nesting_violations" in bars:
        v = res["model"]["nesting_violations"]
        add("nesting violations", v, v <= bars["max_nesting_violations"], f"<= {bars['max_nesting_violations']}")
    if "max_point_outside_range" in bars:
        v = res["model"]["point_outside_range"]
        add("point estimate outside its range", v, v <= bars["max_point_outside_range"], f"<= {bars['max_point_outside_range']}")
    if "beats_strongest_baseline_p" in bars:
        s = res["significance"][res["strongest_baseline"]]
        ok = s["dm_stat"] < 0 and s["p_value"] < bars["beats_strongest_baseline_p"]
        add(f"beats strongest baseline ({res['strongest_baseline']})", float(f"{s['p_value']:.2e}"), ok, f"DM p < {bars['beats_strongest_baseline_p']} and lower error")
    return out


def benchmark(engine: Engine, n_single: int = 200, seed: int = 0) -> dict:
    """Latency of single-bond valuations and throughput of a full-universe batch."""
    st = engine.state
    day = int(st.calendar[-1])
    alive = st.md.bonds.loc[(st.cft.maturity > day + 1) & (st.cft.issue <= day), "isin"].to_numpy()
    t = time.perf_counter()
    engine.value(alive, np.full(len(alive), day + 1))
    batch = time.perf_counter() - t
    rng = np.random.default_rng(seed)
    lat = []
    for isin in rng.choice(alive, n_single):
        t = time.perf_counter()
        engine.value(np.array([isin]), np.array([day + 1]))
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    return {
        "universe_bonds": int(len(alive)),
        "batch_seconds": round(batch, 4),
        "batch_bonds_per_second": round(len(alive) / batch, 1),
        "single_ms_p50": round(float(np.percentile(lat, 50)), 2),
        "single_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "single_ms_p99": round(float(np.percentile(lat, 99)), 2),
    }
