"""Learned components: a point model and a difficulty (scale) model, both LightGBM.

Point model predicts the *residual* r = spread - anchor, where the anchor is the best
rule-based estimate (own last trade adjusted for market moves, else issuer, else segment).
Predicting a correction instead of a level lets a tree model handle spread levels it never saw
in training (trees cannot extrapolate levels; anchors carry the level).

Scale model predicts E|residual error| from the same features, trained on a later, disjoint
window so its targets are honest out-of-sample errors. It powers the normalised conformal score.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from bondval.data import DataError
from bondval.features import FEATURES

# The difficulty (sigma) model does not see the Kalman features: on development worlds they made it
# over-confident for very stale bonds (worst-group coverage 0.860 -> 0.846).
SCALE_EXCLUDE = {"kf_sd", "kf_minus_last"}
SCALE_FEATURES = [f for f in FEATURES if f not in SCALE_EXCLUDE]

POINT_PARAMS = {
    "objective": "huber",
    "alpha": 15.0,
    "learning_rate": 0.04,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l2": 2.0,
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
}
SCALE_PARAMS = {**POINT_PARAMS, "objective": "l2", "num_leaves": 7, "min_data_in_leaf": 60}
SIGMA_FLOOR = 1.5  # bp
MIN_TRAIN_A, MIN_TRAIN_B = 200, 100  # below this, trees overfit: fall back to the anchor
# Small trades scatter more around fair value (odd-lot effect), so larger prints get more weight.
# Generic capped square-root weight; never the simulator's own noise formula.
SIZE_WEIGHT = False  # tested on dev worlds: no gain (MAE 12.45 -> 12.48), so off


def _size_weights(df: pd.DataFrame) -> np.ndarray | None:
    if not SIZE_WEIGHT or "target_size" not in df:
        return None
    s = df["target_size"].to_numpy(dtype=float)
    return np.clip(np.sqrt(s / np.nanmedian(s)), 0.3, 3.0)


@dataclass
class ValuationModel:
    seed: int = 0
    rounds_point: int = 350
    rounds_scale: int = 200
    refit_on_all: bool = True
    mode: str = "unfitted"

    def _ds(self, X: pd.DataFrame, y, weighted: bool = False, cols=None) -> lgb.Dataset:
        w = _size_weights(X) if weighted else None
        return lgb.Dataset(X[cols or FEATURES], label=y, weight=w, categorical_feature=["sector_code", "anchor_kind"],
                           free_raw_data=False)

    def fit(self, train_a: pd.DataFrame, train_b: pd.DataFrame) -> ValuationModel:
        if len(train_a) < MIN_TRAIN_A or len(train_b) < MIN_TRAIN_B:
            return self._fit_anchor_only(pd.concat([train_a, train_b]))
        self.mode = "lightgbm"
        p = {**POINT_PARAMS, "seed": self.seed}
        # 1) point model on window A only -> honest out-of-sample errors on window B
        ra = train_a["target_spread"] - train_a["anchor"]
        self.point = lgb.train(p, self._ds(train_a, ra, weighted=True), num_boost_round=self.rounds_point)
        err_b = np.abs(train_b["target_spread"] - self.predict_point(train_b))
        s = {**SCALE_PARAMS, "seed": self.seed + 1}
        self.scale = lgb.train(s, self._ds(train_b, err_b, cols=SCALE_FEATURES), num_boost_round=self.rounds_scale)
        # 2) final point model on A+B: more market regimes, less period-specific bias.
        #    Conformal calibration happens afterwards on a later window, so validity holds.
        if self.refit_on_all:
            ab = pd.concat([train_a, train_b])
            self.point = lgb.train(p, self._ds(ab, ab["target_spread"] - ab["anchor"], weighted=True),
                                   num_boost_round=self.rounds_point)
        return self

    def _fit_anchor_only(self, ab: pd.DataFrame) -> ValuationModel:
        """Graceful degradation for small markets: point = anchor, difficulty = typical anchor
        error per liquidity group. Conformal calibration on top keeps the coverage guarantee;
        ranges are just wider than with the learned models."""
        if len(ab) < 10:
            raise DataError(f"only {len(ab)} usable training trades; need a longer or larger market history")
        self.mode = "anchor_only"
        err = (ab["target_spread"] - ab["anchor"]).abs()
        self._sigma_all = max(float(err.median()), SIGMA_FLOOR)
        self._sigma_by_group = err.groupby(ab["liq_group"]).median().clip(lower=SIGMA_FLOOR).to_dict()
        return self

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        if self.mode == "anchor_only":
            return X["anchor"].to_numpy(dtype=float).copy()
        return X["anchor"].to_numpy() + self.point.predict(X[FEATURES])

    def predict_sigma(self, X: pd.DataFrame) -> np.ndarray:
        if self.mode == "anchor_only":
            s = X["liq_group"].map(self._sigma_by_group).fillna(self._sigma_all)
            return s.to_numpy(dtype=float)
        return np.maximum(self.scale.predict(X[SCALE_FEATURES]), SIGMA_FLOOR)

    def feature_importance(self) -> pd.Series:
        if self.mode == "anchor_only":
            return pd.Series(0.0, index=FEATURES)
        imp = self.point.feature_importance(importance_type="gain")
        return pd.Series(imp, index=FEATURES).sort_values(ascending=False)
