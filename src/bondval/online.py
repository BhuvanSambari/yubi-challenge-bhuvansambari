"""Online bias correction: learn from the model's own recent mistakes, never from the future.

After the model is fitted, the market can drift so that every valuation leans a few bp to one side for
weeks (the anchor + residual model under-reacts to persistent trends). A desk watching realised prints
would nudge its marks. This does the same, mechanically:

    correction(day) = K * EWMA(residuals of prints on days strictly before `day`), half-life HL days

Only out-of-sample prints (calibration window onward) are used, so residuals are honest. Chosen on
development worlds only: global (not per bucket/sector), HL = 10 days, K = 0.5 (better in 7/7 dev worlds;
K = 1.0 over-corrected after a sector crash).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HALF_LIFE_DAYS = 10.0
STRENGTH = 0.5
MIN_WEIGHT = 0.5  # need about one recent print's worth of evidence before correcting


@dataclass
class OnlineBias:
    half_life: float = HALF_LIFE_DAYS
    strength: float = STRENGTH
    days: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    acc: np.ndarray = field(default_factory=lambda: np.empty(0))
    wts: np.ndarray = field(default_factory=lambda: np.empty(0))

    def fit(self, days, residuals) -> OnlineBias:
        """Store the decayed running sums of residuals at each print day (inclusive)."""
        days = np.asarray(days, dtype=np.int64)
        r = np.asarray(residuals, dtype=float)
        ok = np.isfinite(r)
        days, r = days[ok], r[ok]
        if len(days) == 0:
            self.days, self.acc, self.wts = np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)
            return self
        ud, inv = np.unique(days, return_inverse=True)
        s = np.bincount(inv, weights=r)
        n = np.bincount(inv).astype(float)
        lam = 0.5 ** (1.0 / self.half_life)
        acc, wts = np.empty(len(ud)), np.empty(len(ud))
        a = w = 0.0
        for j in range(len(ud)):
            if j:
                decay = lam ** (ud[j] - ud[j - 1])
                a, w = a * decay, w * decay
            a, w = a + s[j], w + n[j]
            acc[j], wts[j] = a, w
        self.days, self.acc, self.wts = ud, acc, wts
        return self

    def correction(self, query_days) -> np.ndarray:
        """Correction (bp) for each query day, from prints on strictly earlier days only."""
        q = np.asarray(query_days, dtype=np.int64)
        out = np.zeros(len(q))
        if len(self.days) == 0:
            return out
        j = np.searchsorted(self.days, q, side="left") - 1  # last print day < q
        has = j >= 0
        lam = 0.5 ** (1.0 / self.half_life)
        decay = lam ** (q[has] - self.days[j[has]])
        num, den = self.acc[j[has]] * decay, self.wts[j[has]] * decay
        out[has] = np.where(den >= MIN_WEIGHT, self.strength * num / np.maximum(den, 1e-12), 0.0)
        return out


# Volatility scaling of the ranges: same causal EWMA, applied to squared standardised errors.
SCALE_HALF_LIFE_DAYS = 20.0
SCALE_CLIP = (0.5, 4.0)  # bounds on the variance multiplier (ranges at most 2x wider or 0.71x narrower)
SCALE_ON = True


@dataclass
class OnlineScale:
    """Range multiplier sqrt(EWMA of z^2 on strictly earlier days), z = (y - mu) / sigma.

    When the market turns volatile, recent standardised errors grow and every range widens within days,
    before the adaptive (ACI) layer has had time to react; in calm spells ranges tighten. The conformal
    quantiles are calibrated on scores that already include this multiplier, so the coverage guarantee
    is unchanged under exchangeability. With no earlier evidence the multiplier is 1.
    """

    half_life: float = SCALE_HALF_LIFE_DAYS
    clip: tuple = SCALE_CLIP
    ewma: OnlineBias = field(default_factory=OnlineBias)

    def fit(self, days, z) -> OnlineScale:
        z2 = np.asarray(z, dtype=float) ** 2
        self.ewma = OnlineBias(half_life=self.half_life, strength=1.0).fit(days, z2)
        return self

    def factor(self, query_days) -> np.ndarray:
        q = np.asarray(query_days, dtype=np.int64)
        if not SCALE_ON:
            return np.ones(len(q))
        v = self.ewma.correction(q)
        return np.sqrt(np.where(v > 0, np.clip(v, *self.clip), 1.0))
