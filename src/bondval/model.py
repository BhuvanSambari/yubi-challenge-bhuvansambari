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

from bondval.features import FEATURES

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


@dataclass
class ValuationModel:
    seed: int = 0
    rounds_point: int = 350
    rounds_scale: int = 200
    refit_on_all: bool = True

    def _ds(self, X: pd.DataFrame, y) -> lgb.Dataset:
        return lgb.Dataset(X[FEATURES], label=y, categorical_feature=["sector_code", "anchor_kind"], free_raw_data=False)

    def fit(self, train_a: pd.DataFrame, train_b: pd.DataFrame) -> ValuationModel:
        if len(train_a) < 200 or len(train_b) < 100:
            raise ValueError(f"not enough training targets (A={len(train_a)}, B={len(train_b)})")
        p = {**POINT_PARAMS, "seed": self.seed}
        # 1) point model on window A only -> honest out-of-sample errors on window B
        ra = train_a["target_spread"] - train_a["anchor"]
        self.point = lgb.train(p, self._ds(train_a, ra), num_boost_round=self.rounds_point)
        err_b = np.abs(train_b["target_spread"] - self.predict_point(train_b))
        s = {**SCALE_PARAMS, "seed": self.seed + 1}
        self.scale = lgb.train(s, self._ds(train_b, err_b), num_boost_round=self.rounds_scale)
        # 2) final point model on A+B: more market regimes, less period-specific bias.
        #    Conformal calibration happens afterwards on a later window, so validity holds.
        if self.refit_on_all:
            ab = pd.concat([train_a, train_b])
            self.point = lgb.train(p, self._ds(ab, ab["target_spread"] - ab["anchor"]), num_boost_round=self.rounds_point)
        return self

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        return X["anchor"].to_numpy() + self.point.predict(X[FEATURES])

    def predict_sigma(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.scale.predict(X[FEATURES]), SIGMA_FLOOR)

    def feature_importance(self) -> pd.Series:
        imp = self.point.feature_importance(importance_type="gain")
        return pd.Series(imp, index=FEATURES).sort_values(ascending=False)
