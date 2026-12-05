"""Head-to-head benchmark: our design vs common alternatives, on identical splits.

Each row swaps ONE design choice for a well-known alternative, so the table doubles as an
ablation study. Everything is fitted on the same training windows, calibrated on the same
calibration window and scored on the same untouched test window.

Point estimators (scored by MAE / RMSE / bias, Diebold-Mariano vs ours):
  anchor_only         rule-based anchor (last trade + market move -> issuer -> segment), no ML
  ridge_residual      linear (ridge) correction of the anchor           -> is non-linearity needed?
  lgbm_direct_level   LightGBM predicting the spread level, no anchor    -> is the anchor needed?
  lgbm_residual_A     our model without the A+B refit                    -> is the refit needed?
  ours_no_online      our model without the online bias correction       -> is the correction needed?
  ours                LightGBM residual on the anchor, refit on A+B, online bias correction

Ranges at 80/90/95% (all around the same point estimate `ours`, so only the range method varies):
  gaussian            mu +- z * sd(calibration residuals)            parametric, no guarantee
  gaussian_hetero     mu +- z * k * sigma_hat                        parametric, uses difficulty model
  conformal_abs       split conformal on |residual|, one pool        guarantee on average only
  conformal_norm      normalised split conformal, one pool, symmetric
  cqr                 conformalised quantile regression (Romano et al. 2019), LightGBM quantiles
  ours                normalised + Mondrian by liquidity + asymmetric tails

Range metrics: coverage (target = level), worst liquidity-group coverage (conditional validity),
mean width, Winkler interval score (one proper score that trades width against misses; lower is
better), and the Spearman correlation between width and realised error (do wide ranges flag hard
bonds?).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from bondval.conformal import MondrianConformal, conformal_lower_upper, intervals
from bondval.data import DataError, MarketData
from bondval.features import FEATURES, LIQUIDITY_GROUPS
from bondval.metrics import interval_score, point_metrics
from bondval.model import POINT_PARAMS
from bondval.online import OnlineBias, OnlineScale
from bondval.pipeline import fit_engine, load_protocol
from bondval.stats import diebold_mariano

BENCH_LEVELS = (0.8, 0.9, 0.95)
CAT = ["sector_code", "anchor_kind"]


def _lgb(params: dict, X: pd.DataFrame, y, rounds: int) -> lgb.Booster:
    return lgb.train(params, lgb.Dataset(X[FEATURES], label=y, categorical_feature=CAT), num_boost_round=rounds)


def _design(df: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Numeric features standardised on the training frame + one-hot categoricals."""
    num = [f for f in FEATURES if f not in CAT]
    mu, sd = ref[num].mean(), ref[num].std().replace(0, 1)
    parts = [((df[num] - mu) / sd).fillna(0.0).to_numpy()]
    for c in CAT:
        cats = sorted(ref[c].unique())
        parts.append(np.stack([(df[c] == v).to_numpy(float) for v in cats], axis=1))
    parts.append(np.ones((len(df), 1)))
    return np.hstack(parts)


def _ridge(train: pd.DataFrame, y: np.ndarray, lam: float = 10.0):
    X = _design(train, train)
    beta = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    return lambda df: _design(df, train) @ beta


def _range_row(name, y, mu, lo, hi, groups) -> dict:
    row = {"method": name}
    absr = np.abs(y - mu)
    for j, lev in enumerate(BENCH_LEVELS):
        k = int(round(lev * 100))
        inside = (y >= lo[:, j]) & (y <= hi[:, j])
        row[f"cov{k}"] = float(inside.mean())
        row[f"width{k}"] = float(np.mean(hi[:, j] - lo[:, j]))
        row[f"iscore{k}"] = interval_score(y, lo[:, j], hi[:, j], 1 - lev)
        if lev == 0.9:
            per = [inside[groups == g].mean() for g in np.unique(groups) if (groups == g).sum() >= 30]
            row["worst_group_cov90"] = float(min(per))
            row["group_gap90"] = float(max(per) - min(per))
            w = hi[:, j] - lo[:, j]
            row["width_err_spearman"] = float(pd.Series(w).corr(pd.Series(absr), method="spearman")) if np.ptp(w) > 0 else 0.0
    return row


def run_benchmark(md: MarketData, seed: int = 0) -> dict:
    protocol = load_protocol()
    engine, tg, _, cal = fit_engine(md, protocol["split"], seed=seed)
    seen = ~tg["holdout_issuer"]
    A = tg[(tg["split"] == "train_a") & seen]
    B = tg[(tg["split"] == "train_b") & seen]
    AB = pd.concat([A, B])
    C = cal["calib"]
    T = tg[tg["split"] == "test"].reset_index(drop=True)
    yT, yC = T["target_spread"].to_numpy(), C["target_spread"].to_numpy()
    gT, gC = T["liq_group"].to_numpy(), C["liq_group"].to_numpy()
    model = engine.model
    if model.mode != "lightgbm":
        raise DataError("benchmark needs enough history for the LightGBM models")
    p = {**POINT_PARAMS, "seed": seed}

    # ---- point estimators -------------------------------------------------------------
    r_ab = (AB["target_spread"] - AB["anchor"]).to_numpy()
    ridge = _ridge(AB, r_ab)
    direct = _lgb(p, AB, AB["target_spread"], model.rounds_point)
    a_only = _lgb(p, A, A["target_spread"] - A["anchor"], model.rounds_point)
    points = {
        "anchor_only": T["anchor"].to_numpy(),
        "ridge_residual": T["anchor"].to_numpy() + ridge(T),
        "lgbm_direct_level": direct.predict(T[FEATURES]),
        "lgbm_residual_A": T["anchor"].to_numpy() + a_only.predict(T[FEATURES]),
        "ours_no_online": model.predict_point(T),
    }
    # online correction exactly as in evaluate(): residuals of strictly earlier out-of-sample prints
    raw_c, raw_t = model.predict_point(C), points["ours_no_online"]
    dC, dT = C["day"].to_numpy(), T["day"].to_numpy()
    walk = OnlineBias().fit(np.r_[dC, dT], np.r_[yC - raw_c, yT - raw_t])
    points["ours"] = raw_t + walk.correction(dT)
    point_rows = []
    for name, mu in points.items():
        row = {"method": name, **{k: v for k, v in point_metrics(yT, mu).items() if k != "n"}}
        row["stale_mae"] = float(np.mean(np.abs(mu - yT)[gT >= 2]))
        if name != "ours":
            dm = diebold_mariano(np.abs(points["ours"] - yT), np.abs(mu - yT), T["day"].to_numpy())
            row["dm_p_vs_ours"] = dm["p_value"]
            row["ours_better"] = bool(dm["mean_diff"] < 0)
        point_rows.append(row)

    # ---- range methods (same point estimate) ------------------------------------------
    muT, muC = points["ours"], engine.point(C)
    sT, sC = model.predict_sigma(T), model.predict_sigma(C)
    # our sigma includes the causal volatility multiplier, exactly as in evaluate()
    vol = OnlineScale().fit(np.r_[dC, dT], np.r_[cal["z"], (yT - muT) / sT])
    sT, sC = sT * vol.factor(dT), sC * vol.factor(dC)
    resC = yC - muC
    L = len(BENCH_LEVELS)
    ranges = {}
    z = np.array([norm.ppf(0.5 + lev / 2) for lev in BENCH_LEVELS])
    sd = resC.std(ddof=1)
    ranges["gaussian"] = (muT[:, None] - z * sd, muT[:, None] + z * sd)
    k = (resC / sC).std(ddof=1)
    ranges["gaussian_hetero"] = (muT[:, None] - z * k * sT[:, None], muT[:, None] + z * k * sT[:, None])
    sa = np.sort(np.abs(resC))
    qa = np.array([conformal_lower_upper(sa, 2 * (1 - lev))[1] for lev in BENCH_LEVELS])  # one-sided |r| quantile
    ranges["conformal_abs"] = (muT[:, None] - qa, muT[:, None] + qa)
    sn = np.sort(np.abs(resC / sC))
    qn = np.array([conformal_lower_upper(sn, 2 * (1 - lev))[1] for lev in BENCH_LEVELS])
    ranges["conformal_norm"] = (muT[:, None] - qn * sT[:, None], muT[:, None] + qn * sT[:, None])
    # CQR: quantile models of the residual on A+B, conformalised on C (symmetric CQR score)
    lo_c, hi_c = np.empty((len(T), L)), np.empty((len(T), L))
    for j, lev in enumerate(BENCH_LEVELS):
        a = 1 - lev
        qp = {**p, "objective": "quantile"}
        ql = _lgb({**qp, "alpha": a / 2}, AB, r_ab, 300)
        qh = _lgb({**qp, "alpha": 1 - a / 2}, AB, r_ab, 300)
        cl = C["anchor"].to_numpy() + ql.predict(C[FEATURES])
        ch = C["anchor"].to_numpy() + qh.predict(C[FEATURES])
        e = np.sort(np.maximum(cl - yC, yC - ch))
        n = len(e)
        kk = int(np.ceil((n + 1) * lev))
        q = e[min(kk, n) - 1]
        lo_c[:, j] = T["anchor"].to_numpy() + ql.predict(T[FEATURES]) - q
        hi_c[:, j] = T["anchor"].to_numpy() + qh.predict(T[FEATURES]) + q
    ranges["cqr"] = (lo_c, hi_c)
    # ablation: same as ours but symmetric (|score|) quantiles per liquidity group
    zc, qs = np.abs(resC / sC), np.empty((len(T), L))
    for g in np.unique(gT):
        pool = zc[gC == g] if (gC == g).sum() >= 80 else zc
        sp = np.sort(pool)
        qs[gT == g] = [conformal_lower_upper(sp, 2 * (1 - lev))[1] for lev in BENCH_LEVELS]
    ranges["mondrian_norm_sym"] = (muT[:, None] - qs * sT[:, None], muT[:, None] + qs * sT[:, None])
    lq, hq = MondrianConformal().fit(resC / sC, gC).tail_quantiles(gT, BENCH_LEVELS)
    ranges["ours"] = intervals(muT, sT, lq, hq)

    range_rows = []
    for name, (lo, hi) in ranges.items():
        center = muT if name != "cqr" else (lo[:, 1] + hi[:, 1]) / 2
        range_rows.append(_range_row(name, yT, center, lo, hi, gT))
    return {"n_test": int(len(T)), "points": point_rows, "ranges": range_rows,
            "groups": {LIQUIDITY_GROUPS[int(g)]: int((gT == g).sum()) for g in np.unique(gT)}}
