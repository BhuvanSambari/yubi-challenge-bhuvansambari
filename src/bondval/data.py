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

import io
import logging
import re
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
    "face_value": ["face", "par", "par_value", "facevalue"],
}

FREQ_WORDS = {
    "annual": 1, "annually": 1, "yearly": 1, "a": 1, "y": 1,
    "semiannual": 2, "semiannually": 2, "halfyearly": 2, "biannual": 2, "s": 2, "h": 2,
    "quarterly": 4, "q": 4, "monthly": 12, "m": 12,
}
UNSUPPORTED_INSTRUMENT = re.compile(r"float|frn|variable|amorti|step|index|inflation|perpetual|convertible|callable")
AGENCIES = re.compile(r"INDIA RATINGS|CRISIL|ICRA|CARE|BRICKWORK|BWR|ACUITE|FITCH|INFOMERICS|IVR|\bIND\b")
RATING_TOKEN = re.compile(r"(?<![A-Z])(AAA|AA|BBB|BB|A|B|C|D)([+-])?(?![A-Z0-9])")


OPTIONAL = {
    "bonds": ["issue_size_cr", "instrument_type", "callable", "rating", "face_value"],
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
    df = df.rename(columns=lambda c: re.sub(r"[\s\-./]+", "_", str(c).strip().lower().lstrip("\ufeff")).strip("_"))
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


def _find(path: Path) -> Path:
    """`trades.csv` also matches `Trades.CSV` (Windows/Excel exports); an exact match wins."""
    if path.exists() or not path.parent.is_dir():
        return path
    hits = sorted(p for p in path.parent.iterdir() if p.name.lower() == path.name.lower())
    return hits[0] if hits else path


def _read(path: Path, kind: str, optional: bool = False) -> pd.DataFrame | None:
    path = _find(path)
    if not path.exists():
        if optional:
            return None
        raise DataError(f"required input file not found: {path}")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # Excel exports on Windows
    header = text.split("\n", 1)[0]
    sep = max([",", ";", "\t", "|"], key=header.count)
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise DataError(f"{path.name} is empty") from exc
    except pd.errors.ParserError as exc:
        raise DataError(f"{path.name} is not a readable CSV: {str(exc).splitlines()[0]}") from exc
    if df.empty:
        raise DataError(f"{path.name} has a header but no rows")
    return _canonical(df, kind)


def _to_date(s: pd.Series, what: str = "dates", notes: list[str] | None = None) -> pd.Series:
    """ISO dates first; otherwise DD/MM/YYYY vs MM/DD/YYYY decided from the data (a field > 12 settles
    it; if every value is ambiguous, Indian day-first is assumed and noted); then any other format."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    txt = s.astype("string").str.strip()
    n = int(txt.notna().sum())
    iso = pd.to_datetime(txt, format="ISO8601", errors="coerce")
    if n == 0 or iso.notna().sum() >= 0.95 * n:
        return iso.dt.normalize()
    parts = txt.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$").astype(float)
    if parts[0].notna().sum() >= 0.95 * n:
        day_first_seen, month_first_seen = (parts[0] > 12).any(), (parts[1] > 12).any()
        dayfirst = not (month_first_seen and not day_first_seen)
        if not day_first_seen and not month_first_seen and notes is not None:
            notes.append(f"{what}: day/month order ambiguous; assumed DD/MM/YYYY")
        out = pd.to_datetime(txt, dayfirst=dayfirst, format="mixed", errors="coerce")
    else:
        out = pd.to_datetime(txt, dayfirst=True, format="mixed", errors="coerce")
    return out.dt.normalize()


def _num(s: pd.Series) -> pd.Series:
    """Numbers that may carry thousands separators, % signs or stray spaces."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    clean = s.astype("string").str.replace(r"[,%\s₹]", "", regex=True)
    return pd.to_numeric(clean, errors="coerce").astype("float64")


def _frequency(s: pd.Series) -> pd.Series:
    num = _num(s)
    words = s.astype("string").str.lower().str.replace(r"[^a-z]", "", regex=True).map(FREQ_WORDS)
    return num.fillna(words.astype("float64")).astype("float64")


def _tenor_years(s: pd.Series) -> pd.Series:
    """Tenor in years from 5, 5.0, '10Y', '6M', '91D', '2W', '10 yr'."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    m = s.astype("string").str.upper().str.extract(r"^\s*([\d.]+)\s*([DWMY])?")
    unit = m[1].map({"D": 1 / 365, "W": 7 / 365, "M": 1 / 12, "Y": 1.0}).fillna(1.0)
    return (pd.to_numeric(m[0], errors="coerce") * unit.astype("float64")).astype("float64")


def normalise_rating(x) -> str:
    """'CRISIL AA+ (Stable)', '[ICRA]AA', 'IND AA-/Positive', 'AA (CE)' -> 'AA+', 'AA', 'AA-', 'AA'."""
    t = re.sub(r"\(.*?\)", " ", AGENCIES.sub(" ", str(x).upper()))
    m = RATING_TOKEN.search(t)
    return m.group(1) + (m.group(2) or "") if m else str(x).strip().upper()


def _as_decimal_rate(s: pd.Series, what: str, notes: list[str]) -> pd.Series:
    s = _num(s)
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
    bonds["isin"] = bonds["isin"].astype(str).str.strip().str.upper()
    bonds["coupon"] = _as_decimal_rate(bonds["coupon"], "coupon", notes)
    bonds["frequency"] = _frequency(bonds["frequency"])
    bonds["issue_date"] = _to_date(bonds["issue_date"], "bonds.issue_date", notes)
    bonds["maturity_date"] = _to_date(bonds["maturity_date"], "bonds.maturity_date", notes)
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
        bonds["instrument_type"].fillna("fixed").astype(str).str.lower().str.contains(UNSUPPORTED_INSTRUMENT),
        "unsupported instrument (only fixed-coupon bullets are in scope)",
    )
    reject_bonds(bonds["callable"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes", "y", "t"]), "callable bond (embedded option out of scope)")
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
    ratings["date"] = _to_date(ratings["date"], "ratings.date", notes)
    ratings["rating"] = ratings["rating"].map(normalise_rating)
    ratings["notch"] = ratings["rating"].map(RATING_NOTCH)
    unknown = ratings["notch"].isna()
    if unknown.any():
        notes.append(f"{int(unknown.sum())} rating rows not on the scale (treated as unrated)")
    ratings = ratings.dropna(subset=["date"]).sort_values(["issuer_id", "date"]).reset_index(drop=True)

    # ---- government curve -------------------------------------------------------------
    gov = _read(d / "gov_curve.csv", "gov_curve")
    gov["date"] = _to_date(gov["date"], "gov_curve.date", notes)
    gov["tenor_years"] = _tenor_years(gov["tenor_years"])
    gov["yield"] = _as_decimal_rate(gov["yield"], "gov yield", notes)
    bad = gov[["date", "tenor_years", "yield"]].isna().any(axis=1) | (gov["tenor_years"] <= 0)
    if bad.any():
        notes.append(f"dropped {int(bad.sum())} unusable gov curve rows")
    gov = gov.loc[~bad].reset_index(drop=True)

    # ---- trades --------------------------------------------------------------------
    trades = _read(d / "trades.csv", "trades")
    if "trade_id" not in trades:
        trades["trade_id"] = np.arange(len(trades))
    trades["isin"] = trades["isin"].astype(str).str.strip().str.upper()
    trades["trade_date"] = _to_date(trades["trade_date"], "trades.trade_date", notes)
    trades["clean_price"] = _num(trades["clean_price"])
    trades["size_cr"] = _num(trades["size_cr"])
    if "face_value" in bonds:
        # prices quoted per bond (e.g. 1,01,250 on a 1 lakh face) -> per 100 of face
        face = trades["isin"].map(_num(bonds.set_index("isin")["face_value"]))
        # decided per bond from its median print, so a single fat-finger print is rescaled with the rest
        typical = trades.groupby("isin")["clean_price"].transform("median")
        per_bond = (face > 100) & (typical > 2.5 * 100) & (typical > 0.4 * face)
        if per_bond.any():
            notes.append(f"{int(per_bond.sum())} trade prices quoted per bond; rescaled to per 100 of face")
            trades.loc[per_bond, "clean_price"] = trades.loc[per_bond, "clean_price"] / face[per_bond] * 100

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
