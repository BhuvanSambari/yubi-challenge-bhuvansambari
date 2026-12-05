"""Rule-based baselines, all estimated from input data at run time (nothing hard-coded).

* ``last_trade``      carry the bond's last traded spread forward; never-traded bonds get the
                      rating x tenor matrix level. What a naive desk does.
* ``last_trade_adj``  last traded spread + market move since + rating/roll-down change; falls
                      back to the issuer's latest trade, then the segment level. What a careful
                      analyst does -- the *strong* baseline the model must beat.
* ``waterfall``       NSE/CRISIL-style waterfall: own trades within 15 days -> same issuer,
                      similar maturity (+-2y) within 15 days -> segment matrix level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def last_trade(f: pd.DataFrame) -> np.ndarray:
    return np.where(f["has_own"] == 1, f["last_spread"], f["f_now"])


def last_trade_adj(f: pd.DataFrame) -> np.ndarray:
    # the classic analyst rule (single last print + market move), independent of the engine's anchor
    return f["anchor_classic"].to_numpy() if "anchor_classic" in f else f["anchor"].to_numpy()


def waterfall(f: pd.DataFrame) -> np.ndarray:
    own_recent = (f["has_own"] == 1) & (f["days_since"] <= 15)
    issuer_recent = (f["days_since_issuer"] <= 15) & ((f["iss_tau"] - f["tau"]).abs() <= 2)
    issuer_level = f["iss_spread_raw"] - f["f_iss"] + f["f_now"]
    return np.where(own_recent, f["last_spread"], np.where(issuer_recent, issuer_level, f["segment"]))


BASELINES = {"last_trade": last_trade, "last_trade_adj": last_trade_adj, "waterfall": waterfall}
