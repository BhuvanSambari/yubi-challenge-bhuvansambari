"""Synthetic Indian corporate bond market with a *known* fair value for every bond-day.

Why simulate: an illiquid bond has no observable "true price", so on real data you can never
check whether a 90% range really contains the truth 90% of the time. Here the hidden fair
value is known, while the model only sees what a real desk sees: a G-sec curve, rating
actions, static bond terms, and sparse, noisy trade prints.

Hidden state (all spreads in basis points over the G-sec curve at the bond's maturity):
    spread = base(rating, tenor) + sector premium + illiquidity premium + bond offset
             + rating_mult * (market factor + sector factor) + issuer factor
Factors are mean-reverting (Ornstein-Uhlenbeck). Scenarios inject shocks; "sealed" worlds
change the dynamics in ways the model was never developed against.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.curve import nss_loadings
from bondval.pricing import CashflowTable, to_days

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB"]
RATING_PROBS = [0.34, 0.16, 0.15, 0.10, 0.09, 0.07, 0.04, 0.03, 0.02]
BASE_SPREAD = np.array([55, 85, 115, 150, 200, 250, 300, 380, 450], dtype=float)
SECTORS = ["NBFC", "Housing Finance", "Infrastructure", "PSU", "Banking", "Power", "Manufacturing"]
SECTOR_PREMIUM = np.array([25, 30, 15, -15, -5, 10, 0], dtype=float)
GOV_TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30]
SCENARIOS = ("base", "rate_shock", "sector_crash", "downgrade_wave", "liquidity_drought")
WORLDS = ("standard", "regime_switch", "fat_tails", "wide_spreads")


@dataclass
class MarketConfig:
    seed: int = 42
    n_issuers: int = 220
    n_bonds: int = 900
    start: str = "2023-01-02"
    n_days: int = 520  # business days (~2 years)
    snapshot_every: int = 5
    scenario: str = "base"
    world: str = "standard"
    shock_day: int = 430
    intensity_scale: float = 1.0
    noise_scale: float = 1.0
    fat_finger_rate: float = 0.002
    unsupported_rate: float = 0.02  # callable / floating bonds that the engine must reject

    def __post_init__(self):
        if self.scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}")
        if self.world not in WORLDS:
            raise ValueError(f"world must be one of {WORLDS}")


def _ou(rng, n_steps, n_series, theta, sigma, shocks=None, df=None, vol_path=None):
    """Mean-reverting paths; optional fat-tailed innovations and time-varying volatility."""
    x = np.zeros((n_steps, n_series))
    for t in range(1, n_steps):
        if df is None:
            eps = rng.standard_normal(n_series)
        else:
            eps = rng.standard_t(df, n_series) / np.sqrt(df / (df - 2))
        vol = sigma * (vol_path[t] if vol_path is not None else 1.0)
        x[t] = x[t - 1] * (1 - theta) + vol * eps
        if shocks is not None:
            x[t] += shocks[t]
    return x


def simulate(cfg: MarketConfig) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    days = pd.bdate_range(cfg.start, periods=cfg.n_days)
    D = len(days)
    day_int = days.values.astype("datetime64[D]").astype(np.int64)
    shock = cfg.shock_day if cfg.scenario != "base" else None

    # ---- world-specific dynamics -----------------------------------------------------
    df_t = 3 if cfg.world == "fat_tails" else None
    vol_path = np.ones(D)
    if cfg.world == "regime_switch":
        state = 0
        for t in range(D):
            if rng.random() < 1 / 40:
                state = 1 - state
            vol_path[t] = 3.0 if state else 1.0
    level_mult = 1.6 if cfg.world == "wide_spreads" else 1.0
    slope_mult = 1.5 if cfg.world == "wide_spreads" else 1.0
    liq_mult = 0.6 if cfg.world == "wide_spreads" else 1.0

    # ---- government curve (NSS parameters evolve, observed with small noise) ----------
    rate_shocks = np.zeros((D, 1))
    if cfg.scenario == "rate_shock":
        rate_shocks[shock, 0] = 0.015  # +150 bp parallel
    beta0 = 0.071 + _ou(rng, D, 1, 0.01, 0.0004, rate_shocks)[:, 0]
    beta1 = -0.012 + _ou(rng, D, 1, 0.02, 0.0004)[:, 0]
    beta2 = 0.002 + _ou(rng, D, 1, 0.02, 0.0005)[:, 0]
    beta3 = 0.004 + _ou(rng, D, 1, 0.02, 0.0003)[:, 0]
    lam1, lam2 = 1.8, 9.0
    load = nss_loadings(np.array(GOV_TENORS), lam1, lam2)
    gov_true = np.stack([beta0, beta1, beta2, beta3], axis=1) @ load.T  # (D, T)
    gov_obs = gov_true + rng.normal(0, 0.00005, gov_true.shape)
    gov_df = pd.DataFrame(
        {
            "date": np.repeat(days, len(GOV_TENORS)),
            "tenor_years": np.tile(GOV_TENORS, D),
            "yield": gov_obs.ravel().round(6),
        }
    )

    def gov_at(t_idx, tau):
        tau = np.maximum(tau, 1e-6)
        x1, x2 = tau / lam1, tau / lam2
        f1 = (1 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
        return beta0[t_idx] + beta1[t_idx] * f1 + beta2[t_idx] * f2 + beta3[t_idx] * f3

    # ---- issuers: rating path, sector, idiosyncratic factor ----------------------------
    n_i = cfg.n_issuers
    sector = rng.integers(0, len(SECTORS), n_i)
    rating0 = rng.choice(len(RATINGS), n_i, p=RATING_PROBS)
    rating = np.tile(rating0, (D, 1))
    actions = [(days[0], j, rating0[j]) for j in range(n_i)]
    for t in range(1, D):
        rating[t] = rating[t - 1]
        move = rng.random(n_i) < 1 / 500
        for j in np.flatnonzero(move):
            step = 1 if rng.random() < 0.6 else -1
            rating[t, j] = int(np.clip(rating[t, j] + step, 0, len(RATINGS) - 1))
            if rating[t, j] != rating[t - 1, j]:
                actions.append((days[t], j, rating[t, j]))
        if shock is not None and cfg.scenario == "downgrade_wave" and t == shock:
            hit = rng.random(n_i) < 0.15
            for j in np.flatnonzero(hit):
                rating[t:, j] = np.clip(rating[t, j] + 2, 0, len(RATINGS) - 1)
                actions.append((days[t], j, rating[t, j]))
    issuer_static = rng.normal(0, 15, n_i)
    jumps = np.zeros((D, n_i))
    if cfg.world == "fat_tails":
        jumps = (rng.random((D, n_i)) < 0.001) * rng.choice([-60.0, 60.0], (D, n_i))
    issuer_f = _ou(rng, D, n_i, 0.02, 1.5, jumps, df_t, vol_path)

    market_f = _ou(rng, D, 1, 0.01, 1.2, None, df_t, vol_path)[:, 0]
    sector_shock = np.zeros((D, len(SECTORS)))
    if cfg.scenario == "sector_crash":
        sector_shock[shock, [0, 1]] = 200.0  # NBFC + housing finance blow-out
    sector_f = _ou(rng, D, len(SECTORS), 0.02, 1.0, sector_shock, df_t, vol_path)

    # ---- bonds ---------------------------------------------------------------------
    n_b = cfg.n_bonds
    issuer_of = rng.integers(0, n_i, n_b)
    tenor0 = rng.choice([3, 5, 7, 10, 15], n_b, p=[0.25, 0.35, 0.2, 0.15, 0.05])
    issue_offset = rng.integers(-int(365 * 6), int(365 * 1.5), n_b)
    issue = pd.Timestamp(cfg.start) + pd.to_timedelta(issue_offset, unit="D")
    maturity = issue + pd.to_timedelta((tenor0 * 365.25).astype(int), unit="D")
    alive_enough = maturity > pd.Timestamp(cfg.start) + pd.Timedelta(days=200)
    maturity = maturity.where(alive_enough, maturity + pd.to_timedelta(((tenor0 + 5) * 365.25).astype(int), unit="D"))
    frequency = rng.choice([1, 2, 4], n_b, p=[0.7, 0.25, 0.05])
    size_cr = np.clip(np.exp(rng.normal(np.log(300), 1.1, n_b)), 25, 5000).round(0)
    bond_offset = rng.normal(0, 6, n_b)
    illiq_prem = 10 * np.maximum(0, np.log10(1000 / size_cr))
    isin = np.array([f"INE{j:03d}{k:05d}" for k, j in enumerate(issuer_of)])
    instrument = np.where(rng.random(n_b) < cfg.unsupported_rate, "floating", "fixed")
    callable_ = rng.random(n_b) < cfg.unsupported_rate

    def spread_matrix(t_idx, b_idx):
        """True spread (bp) for arrays of (day, bond)."""
        j = issuer_of[b_idx]
        r = rating[t_idx, j]
        tau = (to_days(maturity[b_idx]) - day_int[t_idx]) / 365.0
        notch = r.astype(float)
        base = level_mult * BASE_SPREAD[r] + slope_mult * (3 + 1.5 * notch) * np.clip(tau, 0, 15)
        mult = 0.7 + 0.25 * notch
        s = (
            base
            + SECTOR_PREMIUM[sector[j]]
            + illiq_prem[b_idx]
            + bond_offset[b_idx]
            + issuer_static[j]
            + mult * (market_f[t_idx] + sector_f[t_idx, sector[j]])
            + issuer_f[t_idx, j]
        )
        return np.maximum(s, 5.0), tau

    # coupon at issue ~ prevailing yield, rounded to 5 bp (uses day 0 curve for old bonds)
    coupon = np.empty(n_b)
    s0, tau0 = spread_matrix(np.zeros(n_b, dtype=int), np.arange(n_b))
    coupon[:] = np.round((gov_at(np.zeros(n_b, dtype=int), tenor0.astype(float)) + s0 / 1e4) * 2000) / 2000

    bonds = pd.DataFrame(
        {
            "isin": isin,
            "issuer_id": [f"ISS{j:03d}" for j in issuer_of],
            "sector": np.array(SECTORS)[sector[issuer_of]],
            "coupon": coupon.round(5),
            "frequency": frequency,
            "issue_date": issue.date,
            "maturity_date": maturity.date,
            "face_value": 100.0,
            "issue_size_cr": size_cr,
            "instrument_type": instrument,
            "callable": callable_,
        }
    )
    cft = CashflowTable.from_bonds(bonds)

    # ---- trades: sparse Poisson arrivals, more after big moves (selection effect) -----
    age_years = (day_int[:, None] - to_days(bonds["issue_date"])[None, :]) / 365.0
    alive = (day_int[:, None] >= to_days(bonds["issue_date"])[None, :]) & (
        day_int[:, None] < to_days(bonds["maturity_date"])[None, :] - 3
    )
    rating_liq = np.array([1.6, 1.3, 1.1, 0.9, 0.7, 0.6, 0.5, 0.4, 0.4])
    lam = (
        0.009
        * (size_cr / 100) ** 0.6
        * rating_liq[rating0[issuer_of]]
        * (np.exp(-np.clip(age_years, 0, None) / 1.5) + 0.35)
        * cfg.intensity_scale
        * liq_mult
    )
    dm = np.abs(np.diff(market_f, prepend=market_f[0]))
    lam = lam * (1 + np.minimum(dm / 1.2, 3))[:, None]
    noise_mult = np.ones(D)
    if cfg.scenario == "liquidity_drought":
        lam[shock:] *= 0.25
        noise_mult[shock:] = 1.5
    lam = np.clip(lam, 0.0003, 1.5) * alive
    counts = rng.poisson(lam)
    t_idx, b_idx = np.nonzero(counts)
    reps = counts[t_idx, b_idx]
    t_idx, b_idx = np.repeat(t_idx, reps), np.repeat(b_idx, reps)
    n_tr = len(t_idx)
    true_s, tau_tr = spread_matrix(t_idx, b_idx)
    true_y = gov_at(t_idx, tau_tr) + true_s / 1e4
    size = np.clip(np.exp(rng.normal(np.log(5), 1.0, n_tr)), 0.1, 500).round(2)
    side = rng.choice([-1.0, 1.0], n_tr)
    half_spread = (3 + 6 / np.sqrt(size)) * noise_mult[t_idx] * cfg.noise_scale
    noise = rng.normal(0, 1, n_tr) * (2 + 6 / np.sqrt(size)) * noise_mult[t_idx] * cfg.noise_scale
    obs_y = true_y + (side * half_spread + noise) / 1e4
    clean = cft.clean_price(b_idx, day_int[t_idx], obs_y)
    fat = rng.random(n_tr) < cfg.fat_finger_rate
    clean_reported = np.where(fat, clean * rng.choice([10.0, 0.1, 1.09], n_tr), clean)
    order = np.lexsort((b_idx, t_idx))
    trades = pd.DataFrame(
        {
            "trade_id": np.arange(n_tr),
            "isin": isin[b_idx[order]],
            "trade_date": days[t_idx[order]].date,
            "clean_price": clean_reported[order].round(4),
            "size_cr": size[order],
        }
    )
    trade_truth = pd.DataFrame(
        {
            "trade_id": np.arange(n_tr),
            "is_fat_finger": fat[order],
            "true_spread_bps": true_s[order],
            "true_clean_price": cft.clean_price(b_idx[order], day_int[t_idx[order]], true_y[order]),
        }
    )

    # ---- hidden fair values on snapshot days -----------------------------------------
    snap_days = np.arange(0, D, cfg.snapshot_every)
    st, sb = np.meshgrid(snap_days, np.arange(n_b), indexing="ij")
    st, sb = st.ravel(), sb.ravel()
    keep = alive[st, sb]
    st, sb = st[keep], sb[keep]
    fs, ftau = spread_matrix(st, sb)
    fy = gov_at(st, ftau) + fs / 1e4
    fair = pd.DataFrame(
        {
            "date": days[st].date,
            "isin": isin[sb],
            "true_spread_bps": fs.round(4),
            "true_yield": fy,
            "true_clean_price": cft.clean_price(sb, day_int[st], fy),
        }
    )

    ratings = pd.DataFrame(
        [(d.date(), f"ISS{j:03d}", RATINGS[r]) for d, j, r in actions], columns=["date", "issuer_id", "rating"]
    )
    return {
        "bonds": bonds,
        "trades": trades,
        "gov_curve": gov_df,
        "ratings": ratings,
        "truth/fair_values": fair,
        "truth/trade_truth": trade_truth,
    }


def write_market(cfg: MarketConfig, out: Path) -> dict[str, int]:
    out = Path(out)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    frames = simulate(cfg)
    counts = {}
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.csv", index=False)
        counts[name] = len(frame)
    (out / "manifest.json").write_text(json.dumps({"config": asdict(cfg), "rows": counts}, indent=1, default=str))
    return counts
