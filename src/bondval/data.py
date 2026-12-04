"""Input loading and validation.

Contract (CSV files in one directory; see README "Input format"):
    bonds.csv      isin, issuer_id, sector, coupon, frequency, issue_date, maturity_date
                   [issue_size_cr, instrument_type, callable, rating]
    trades.csv     isin, trade_date, clean_price, size_cr
    gov_curve.csv  date, tenor_years, yield
    ratings.csv    date, issuer_id, rating            (optional if bonds.csv has `rating`)

Principles: never crash the batch on a bad row; reject it with a reason. Fail loudly (DataError,
clear message, exit code 2) only when a whole file or a required column is unusable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.conventions import SUPPORTED_FREQUENCIES

log = logging.getLogger(__name__)

RATING_SCALE = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B", "C", "D"]
RATING_NOTCH = {r: i for i, r in enumerate(RATING_SCALE)}

REQUIRED = {
    "bonds": ["isin", "issuer_id", "sector", "coupon", "frequency", "issue_date", "maturity_date"],
    "trades": ["isin", "trade_date", "clean_price", "size_cr"],
    "gov_curve": ["date", "tenor_years", "yield"],
    "ratings": ["date", "issuer_id", "rating"],
}
ALIASES = {
    "isin": ["isin_code", "security_id", "bond_id"],
    "issuer_id": ["issuer", "issuer_name", "issuer_code"],
    "coupon": ["coupon_rate", "cpn"],
    "frequency": ["coupon_frequency", "freq"],
    "issue_date": ["issue", "allotment_date"],
    "maturity_date": ["maturity", "redemption_date"],
    "trade_date": ["date", "trade_dt", "timestamp", "settlement_date"],
    "clean_price": ["price", "px", "trade_price"],
    "size_cr": ["size", "volume_cr", "quantity_cr", "trade_size"],
    "tenor_years": ["tenor", "maturity_years"],
    "yield": ["yld", "ytm", "rate"],
    "rating": ["credit_rating", "rating_grade"],
}


OPTIONAL = {
    "bonds": ["issue_size_cr", "instrument_type", "callable", "rating"],
    "trades": ["trade_id"],
    "gov_curve": [],
    "ratings": [],
}


class DataError(ValueError):
    """Input is unusable as a whole (missing file / required column)."""


@dataclass
class MarketData:
    bonds: pd.DataFrame
    trades: pd.DataFrame
    gov: pd.DataFrame
    ratings: pd.DataFrame
    rejected: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["source", "key", "reason"]))
    notes: list[str] = field(default_factory=list)


def _canonical(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    df = df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    wanted = set(REQUIRED[kind]) | set(OPTIONAL[kind])
    for canon, alts in ALIASES.items():
        if canon in wanted and canon not in df.columns:
            for a in alts:
                if a in df.columns:
                    df = df.rename(columns={a: canon})
                    break
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        raise DataError(f"{kind}.csv is missing required column(s) {missing}; found {list(df.columns)}")
    return df


def _read(path: Path, kind: str, optional: bool = False) -> pd.DataFrame | None:
    if not path.exists():
        if optional:
            return None
        raise DataError(f"required input file not found: {path}")
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DataError(f"{path.name} is empty") from exc
    if df.empty:
        raise DataError(f"{path.name} has a header but no rows")
    return _canonical(df, kind)


def _to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", dayfirst=False).dt.normalize()


def _as_decimal_rate(s: pd.Series, what: str, notes: list[str]) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.dropna().median() > 1.0:  # quoted in percent (e.g. 8.25) -> decimal
        notes.append(f"{what} looked like percentages; divided by 100")
        s = s / 100.0
    return s


def load_market(directory: str | Path) -> MarketData:
    d = Path(directory)
    notes: list[str] = []
    rejected: list[tuple[str, str, str]] = []

    # ---- bonds ---------------------------------------------------------------------
    bonds = _read(d / "bonds.csv", "bonds")
    bonds["isin"] = bonds["isin"].astype(str).str.strip()
    bonds["coupon"] = _as_decimal_rate(bonds["coupon"], "coupon", notes)
    bonds["frequency"] = pd.to_numeric(bonds["frequency"], errors="coerce")
    bonds["issue_date"] = _to_date(bonds["issue_date"])
    bonds["maturity_date"] = _to_date(bonds["maturity_date"])
    bonds["sector"] = bonds["sector"].fillna("UNKNOWN").astype(str)
    if "issue_size_cr" not in bonds:
        bonds["issue_size_cr"] = np.nan
        notes.append("issue_size_cr not provided; model runs without it")
    if "instrument_type" not in bonds:
        bonds["instrument_type"] = "fixed"
    if "callable" not in bonds:
        bonds["callable"] = False

    def reject_bonds(mask: pd.Series, reason: str) -> None:
        nonlocal bonds
        for key in bonds.loc[mask, "isin"]:
            rejected.append(("bonds", key, reason))
        bonds = bonds.loc[~mask]

    reject_bonds(bonds["isin"].duplicated(keep="first"), "duplicate ISIN (kept first row)")
    reject_bonds(bonds[["coupon", "frequency", "issue_date", "maturity_date"]].isna().any(axis=1), "missing or unparseable terms")
    reject_bonds(~bonds["frequency"].isin(SUPPORTED_FREQUENCIES), "unsupported coupon frequency")
    reject_bonds(bonds["maturity_date"] <= bonds["issue_date"], "maturity on or before issue date")
    reject_bonds((bonds["coupon"] < 0) | (bonds["coupon"] > 0.5), "coupon outside [0%, 50%]")
    reject_bonds(
        bonds["instrument_type"].astype(str).str.lower() != "fixed",
        "unsupported instrument (only fixed-coupon bullets are in scope)",
    )
    reject_bonds(bonds["callable"].astype(str).str.lower().isin(["true", "1", "yes"]), "callable bond (embedded option out of scope)")
    bonds["frequency"] = bonds["frequency"].astype(int)
    bonds = bonds.reset_index(drop=True)

    # ---- ratings -------------------------------------------------------------------
    ratings = _read(d / "ratings.csv", "ratings", optional=True)
    if ratings is None:
        if "rating" not in bonds:
            raise DataError("no ratings.csv and bonds.csv has no `rating` column")
        first = bonds.groupby("issuer_id")["issue_date"].min()
        ratings = bonds.drop_duplicates("issuer_id")[["issuer_id", "rating"]].assign(
            date=lambda x: x["issuer_id"].map(first)
        )
        notes.append("ratings.csv missing; using static bond ratings")
    ratings["date"] = _to_date(ratings["date"])
    ratings["rating"] = ratings["rating"].astype(str).str.strip().str.upper()
    ratings["notch"] = ratings["rating"].map(RATING_NOTCH)
    unknown = ratings["notch"].isna()
    if unknown.any():
        notes.append(f"{int(unknown.sum())} rating rows not on the scale (treated as unrated)")
    ratings = ratings.dropna(subset=["date"]).sort_values(["issuer_id", "date"]).reset_index(drop=True)

    # ---- government curve -------------------------------------------------------------
    gov = _read(d / "gov_curve.csv", "gov_curve")
    gov["date"] = _to_date(gov["date"])
    gov["tenor_years"] = pd.to_numeric(gov["tenor_years"], errors="coerce")
    gov["yield"] = _as_decimal_rate(gov["yield"], "gov yield", notes)
    bad = gov[["date", "tenor_years", "yield"]].isna().any(axis=1) | (gov["tenor_years"] <= 0)
    if bad.any():
        notes.append(f"dropped {int(bad.sum())} unusable gov curve rows")
    gov = gov.loc[~bad].reset_index(drop=True)

    # ---- trades --------------------------------------------------------------------
    trades = _read(d / "trades.csv", "trades")
    if "trade_id" not in trades:
        trades["trade_id"] = np.arange(len(trades))
    trades["isin"] = trades["isin"].astype(str).str.strip()
    trades["trade_date"] = _to_date(trades["trade_date"])
    trades["clean_price"] = pd.to_numeric(trades["clean_price"], errors="coerce")
    trades["size_cr"] = pd.to_numeric(trades["size_cr"], errors="coerce")

    def reject_trades(mask: pd.Series, reason: str) -> None:
        nonlocal trades
        for key in trades.loc[mask, "trade_id"]:
            rejected.append(("trades", str(key), reason))
        trades = trades.loc[~mask]

    reject_trades(trades[["trade_date", "clean_price", "size_cr"]].isna().any(axis=1), "missing or unparseable field")
    reject_trades(trades["clean_price"] <= 0, "non-positive price")
    reject_trades(trades["size_cr"] <= 0, "non-positive size")
    reject_trades(~trades["isin"].isin(bonds["isin"]), "unknown or rejected ISIN")
    terms = bonds.set_index("isin")[["issue_date", "maturity_date"]]
    t_issue = trades["isin"].map(terms["issue_date"])
    t_mat = trades["isin"].map(terms["maturity_date"])
    reject_trades((trades["trade_date"] < t_issue) | (trades["trade_date"] >= t_mat), "trade outside bond life")
    dup = trades.duplicated(["isin", "trade_date", "clean_price", "size_cr"], keep="first")
    reject_trades(dup, "exact duplicate print")
    trades = trades.sort_values(["trade_date", "isin", "trade_id"], kind="mergesort").reset_index(drop=True)

    if trades.empty:
        raise DataError("no usable trades after validation")
    if gov.empty:
        raise DataError("no usable government curve rows after validation")

    rej = pd.DataFrame(rejected, columns=["source", "key", "reason"])
    for n in notes:
        log.info(n)
    return MarketData(bonds=bonds, trades=trades, gov=gov, ratings=ratings, rejected=rej, notes=notes)
