"""Market state and point-in-time features.

Everything a valuation at day ``t`` sees comes from information *available before t*:
trades are keyed by their availability date and joined with ``allow_exact_matches=False``.
A metamorphic test rewrites every trade after a cut-off date and checks that valuations on
or before the cut-off do not move by a single bit.

Pipeline of this module
    1. observed spread of every trade over the fitted G-sec curve
    2. spread matrix f(rating, tenor), estimated from training-window trades only, then frozen
    3. bad-print screen: big deviations from peers are quarantined until another trade confirms
    4. bond-day observations (size-weighted) keyed by availability date
    5. adaptive daily indices: rating-bucket level and sector level (robust, median based)
    5b. per-bond Kalman filter and joint bucket + issuer + bond state-space filter (bondval.joint)
    6. features for arbitrary (isin, date) queries, including the "anchor" estimate
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bondval.curve import YieldCurves
from bondval.data import DataError, MarketData
from bondval.joint import JointFilter
from bondval.pricing import CashflowTable

TENOR_EDGES = np.array([0, 2, 4, 6, 9, 40.0])
TENOR_MIDS = np.array([1.0, 3.0, 5.0, 7.5, 12.0])
BUCKET_OF_NOTCH = np.array([0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3])  # AAA | AA | A | BBB-and-below
N_BUCKETS = 4
SUSPECT_BPS = 150.0
CONFIRM_DAYS = 5
LIQUIDITY_GROUPS = ["fresh", "recent", "stale", "very_stale"]
# "kalman": own-trade anchor = segment level + a per-bond Kalman-filtered offset over ALL past prints
# (big prints count more, old information fades). "last": offset from the single last print day.
ANCHOR_MODE = "last"  # dev worlds: Kalman as anchor 12.38 bp; as extra features (kf_sd, kf_minus_last) 12.18 bp
GROUP_EDGES_DAYS = [7, 30, 120]

FEATURES = [
    "notch",
    "tau",
    "coupon",
    "log_size",
    "age",
    "frequency",
    "sector_code",
    "has_own",
    "days_since",
    "last_size",
    "n_obs_30",
    "n_obs_90",
    "n_obs_365",
    "rating_change",
    "own_offset",
    "issuer_offset",
    "days_since_issuer",
    "move_since",
    "g_level",
    "s_level",
    "g_vol",
    "anchor_kind",
    "anchor_minus_segment",
    "kf_sd",
    "kf_minus_last",
    "ss_dev",
    "ss_sd",
]


def bucket_of(notch: np.ndarray) -> np.ndarray:
    n = np.nan_to_num(notch, nan=3).astype(int).clip(0, len(BUCKET_OF_NOTCH) - 1)
    return BUCKET_OF_NOTCH[n]


def liquidity_group(days_since: np.ndarray) -> np.ndarray:
    d = np.where(np.isnan(days_since), 1e9, days_since)
    return np.digitize(d, GROUP_EDGES_DAYS, right=True)


class SpreadMatrix:
    """Median spread by (rating notch, tenor bucket), linearly interpolated in tenor.

    Estimated from data (never hard-coded). Missing notches are interpolated across the rating
    scale; unrated bonds use the all-ratings curve.
    """

    def fit(self, notch: np.ndarray, tau: np.ndarray, spread: np.ndarray) -> SpreadMatrix:
        n_notch = len(BUCKET_OF_NOTCH)
        grid = np.full((n_notch, len(TENOR_MIDS)), np.nan)
        tb = np.clip(np.digitize(tau, TENOR_EDGES) - 1, 0, len(TENOR_MIDS) - 1)
        ok = ~np.isnan(notch) & ~np.isnan(spread)
        for r in range(n_notch):
            for k in range(len(TENOR_MIDS)):
                m = ok & (notch == r) & (tb == k)
                if m.sum() >= 3:
                    grid[r, k] = np.median(spread[m])
        overall = np.array(
            [np.median(spread[ok & (tb == k)]) if (ok & (tb == k)).sum() else np.nan for k in range(len(TENOR_MIDS))]
        )
        overall = pd.Series(overall).interpolate(limit_direction="both").to_numpy()
        # fill tenor gaps within a notch, then notch gaps across the scale
        for r in range(n_notch):
            row = pd.Series(grid[r])
            if row.notna().sum() >= 1:
                filled = row.interpolate(limit_direction="both")
                # keep the overall term-structure shape where a notch has only one point
                if row.notna().sum() == 1:
                    k0 = int(row.first_valid_index())
                    filled = pd.Series(overall - overall[k0] + row[k0])
                grid[r] = filled.to_numpy()
        df = pd.DataFrame(grid)
        df = df.interpolate(axis=0, limit_direction="both")
        if df.isna().all().all():
            df[:] = np.tile(overall, (n_notch, 1))
        self.grid = df.to_numpy()
        self.overall = overall
        return self

    def level(self, notch: np.ndarray, tau: np.ndarray) -> np.ndarray:
        notch = np.asarray(notch, dtype=float)
        tau = np.clip(np.asarray(tau, dtype=float), TENOR_MIDS[0], TENOR_MIDS[-1])
        out = np.empty(len(tau))
        known = ~np.isnan(notch)
        idx = np.clip(np.nan_to_num(notch, nan=0).astype(int), 0, len(self.grid) - 1)
        # piecewise-linear interpolation over tenor mid-points for each row
        k = np.clip(np.searchsorted(TENOR_MIDS, tau) - 1, 0, len(TENOR_MIDS) - 2)
        w = (tau - TENOR_MIDS[k]) / (TENOR_MIDS[k + 1] - TENOR_MIDS[k])
        rated = self.grid[idx, k] * (1 - w) + self.grid[idx, k + 1] * w
        unrated = self.overall[k] * (1 - w) + self.overall[k + 1] * w
        out[:] = np.where(known, rated, unrated)
        return out


@dataclass
class MarketState:
    md: MarketData
    cft: CashflowTable
    curves: YieldCurves
    calendar: np.ndarray  # int days with a G-sec curve
    fit_end: int  # last day (exclusive) used to estimate the spread matrix
    matrix: SpreadMatrix = field(init=False)
    trades: pd.DataFrame = field(init=False)
    obs: pd.DataFrame = field(init=False)
    g_index: np.ndarray = field(init=False)  # (len(calendar), N_BUCKETS)
    s_index: np.ndarray = field(init=False)  # (len(calendar), n_sectors)
    sectors: list[str] = field(init=False)
    joint: JointFilter = field(init=False)

    # ---------------------------------------------------------------------------------
    @classmethod
    def build(cls, md: MarketData, fit_end_day: int) -> MarketState:
        cft = CashflowTable.from_bonds(md.bonds)
        curves = YieldCurves(md.gov)
        st = cls(md=md, cft=cft, curves=curves, calendar=curves.dates, fit_end=int(fit_end_day))
        st.sectors = sorted(md.bonds["sector"].unique())
        st._observe_trades()
        st._fit_matrix()
        st._screen()
        st._bond_day_obs()
        st._indices()
        st._kalman()
        st._joint()
        return st

    def days(self, ts) -> np.ndarray:
        return pd.to_datetime(pd.Series(ts)).values.astype("datetime64[D]").astype(np.int64)

    def notch_asof(self, issuers: np.ndarray, days: np.ndarray, inclusive: bool = False) -> np.ndarray:
        """Issuer rating notch from rating actions strictly before (or on) each day."""
        r = self.md.ratings
        q = pd.DataFrame({"issuer_id": issuers, "d": days, "i": np.arange(len(days))}).sort_values("d")
        rr = pd.DataFrame({"issuer_id": r["issuer_id"], "d": self.days(r["date"]), "notch": r["notch"]}).sort_values("d")
        m = pd.merge_asof(q, rr, on="d", by="issuer_id", allow_exact_matches=inclusive, direction="backward")
        return m.sort_values("i")["notch"].to_numpy(dtype=float)

    def _observe_trades(self) -> None:
        t = self.md.trades.copy()
        b = self.cft.index_of(t["isin"])
        d = self.days(t["trade_date"])
        y = self.cft.yield_from_clean(b, d, t["clean_price"].to_numpy(), on_fail="nan")
        tau = (self.cft.maturity[b] - d) / 365.0
        has_curve = d >= self.calendar[0]
        gov = np.full(len(d), np.nan)
        gov[has_curve] = self.curves.yield_at(d[has_curve], tau[has_curve])
        t["b"], t["day"], t["tau"], t["yield"] = b, d, tau, y
        # rounded to 1e-4 bp: SIMD/libm last-bit differences between CPUs must not move tree splits
        t["spread"] = np.round((y - gov) * 1e4, 4)
        t["issuer_id"] = self.md.bonds["issuer_id"].to_numpy()[b]
        t["sector"] = self.md.bonds["sector"].to_numpy()[b]
        t["notch"] = self.notch_asof(t["issuer_id"].to_numpy(), d, inclusive=False)
        implausible = ~np.isfinite(t["spread"]) | (t["spread"] < -300) | (t["spread"] > 3000)
        t["status"] = np.where(implausible, "rejected_implausible", "ok")
        self.trades = t

    def _fit_matrix(self) -> None:
        t = self.trades
        m = (t["status"] == "ok") & (t["day"] < self.fit_end)
        if m.sum() < 30:
            raise DataError(
                "fewer than 30 usable trades in the training window; supply a longer or larger market history"
            )
        self.matrix = SpreadMatrix().fit(t.loc[m, "notch"].to_numpy(), t.loc[m, "tau"].to_numpy(), t.loc[m, "spread"].to_numpy())

    def _screen(self) -> None:
        """Quarantine prints that disagree with peers by > SUSPECT_BPS until confirmed.

        Reference = median residual of the same rating bucket & sector over the previous
        20 calendar days (falls back to rating bucket only). A suspect print is released on
        the first day another bond in the same sector moves the same way by > half the
        threshold within CONFIRM_DAYS; otherwise it never enters the model.
        """
        t = self.trades
        ok = (t["status"] == "ok").to_numpy()
        resid = t["spread"].to_numpy() - self.matrix.level(t["notch"].to_numpy(), t["tau"].to_numpy())
        bucket = bucket_of(t["notch"].to_numpy())
        sector = t["sector"].to_numpy()
        day = t["day"].to_numpy()
        isin = t["isin"].to_numpy()
        dev = np.full(len(t), np.nan)
        order = np.argsort(day, kind="mergesort")
        for key_cols in (("bucket", "sector"), ("bucket",)):
            frame = pd.DataFrame({"bucket": bucket, "sector": sector, "day": day, "r": resid, "ok": ok})
            for _, g in frame[frame["ok"]].groupby(list(key_cols)):
                gd, gr = g["day"].to_numpy(), g["r"].to_numpy()
                srt = np.argsort(gd, kind="mergesort")
                gd, gr = gd[srt], gr[srt]
                idx = g.index.to_numpy()[srt]
                lo = np.searchsorted(gd, gd - 20, side="left")
                hi = np.searchsorted(gd, gd, side="left")
                for j in range(len(gd)):
                    if np.isnan(dev[idx[j]]) and hi[j] - lo[j] >= 3:
                        dev[idx[j]] = gr[j] - np.median(gr[lo[j] : hi[j]])
        suspect = ok & (np.abs(np.nan_to_num(dev)) > SUSPECT_BPS)
        release = np.where(suspect, np.iinfo(np.int64).max, day)
        for i in np.flatnonzero(suspect):
            near = (
                ok
                & (sector == sector[i])
                & (isin != isin[i])
                & (np.abs(day - day[i]) <= CONFIRM_DAYS)
                & (np.sign(np.nan_to_num(dev)) == np.sign(dev[i]))
                & (np.abs(np.nan_to_num(dev)) > SUSPECT_BPS / 2)
            )
            if near.any():
                release[i] = max(day[i], day[near].min())
        del order
        t["deviation"] = dev
        t["suspect"] = suspect
        t["avail"] = release  # available to the model for valuations strictly after this day
        t.loc[suspect & (release == np.iinfo(np.int64).max), "status"] = "quarantined"
        t.loc[suspect & (release != np.iinfo(np.int64).max), "status"] = "confirmed_move"
        self.trades = t

    def _bond_day_obs(self) -> None:
        t = self.trades[self.trades["status"].isin(["ok", "confirmed_move"])].copy()
        t["w"] = t["size_cr"].clip(upper=50.0)
        t["ws"] = t["w"] * t["spread"]
        g = t.groupby(["isin", "day", "avail"], sort=True)
        obs = g.agg(
            b=("b", "first"),
            issuer_id=("issuer_id", "first"),
            sector=("sector", "first"),
            notch=("notch", "first"),
            tau=("tau", "first"),
            w=("w", "sum"),
            ws=("ws", "sum"),
            size=("size_cr", "sum"),
            n_trades=("trade_id", "count"),
        ).reset_index()
        obs["spread"] = obs["ws"] / obs["w"]
        obs["resid"] = obs["spread"] - self.matrix.level(obs["notch"].to_numpy(), obs["tau"].to_numpy())
        self.obs = obs.drop(columns=["ws"]).sort_values(["avail", "isin"], kind="mergesort").reset_index(drop=True)

    def _indices(self, n0: float = 3.0) -> None:
        """Adaptive robust indices: level += k * (median_today - level), k = n / (n + n0)."""
        cal = self.calendar
        obs = self.obs[self.obs["avail"] == self.obs["day"]]  # same-day info only, no delayed releases
        pos = np.searchsorted(cal, obs["day"].to_numpy())
        valid = (pos < len(cal)) & (cal[np.minimum(pos, len(cal) - 1)] == obs["day"].to_numpy())
        obs = obs[valid]
        pos = pos[valid]
        bucket = bucket_of(obs["notch"].to_numpy())
        sec = pd.Categorical(obs["sector"], categories=self.sectors).codes
        resid = obs["resid"].to_numpy()
        G = np.zeros((len(cal), N_BUCKETS))
        S = np.zeros((len(cal), len(self.sectors)))
        by_day = pd.Series(np.arange(len(obs))).groupby(pos).apply(list).to_dict()
        g_lvl = np.zeros(N_BUCKETS)
        s_lvl = np.zeros(len(self.sectors))
        for d in range(len(cal)):
            rows = by_day.get(d)
            if rows:
                rows = np.array(rows)
                for gb in np.unique(bucket[rows]):
                    m = rows[bucket[rows] == gb]
                    k = len(m) / (len(m) + n0)
                    g_lvl[gb] += k * (np.median(resid[m]) - g_lvl[gb])
                r2 = resid[rows] - g_lvl[bucket[rows]]
                for sc in np.unique(sec[rows]):
                    m = sec[rows] == sc
                    k = m.sum() / (m.sum() + n0)
                    s_lvl[sc] += k * (np.median(r2[m]) - s_lvl[sc])
            G[d] = g_lvl
            S[d] = s_lvl
        self.g_index, self.s_index = G, S

    # ---------------------------------------------------------------------------------
    def _kalman(self) -> None:
        """Local-level Kalman filter per bond on its offset from the segment level.

        offset_k = spread_k - segment(day_k); state x drifts as a random walk (variance q per day);
        each print observes x with noise r * w_ref / w (bigger prints are more precise). Prior x ~ N(0, p0):
        a bond with one noisy print is shrunk toward its segment. q, r, p0 are estimated by method of
        moments on prints before the fit cut-off only (no look-ahead into the evaluation windows).
        """
        o = self.obs
        sec = pd.Categorical(o["sector"], categories=self.sectors).codes
        notch = o["notch"].to_numpy(dtype=float)
        day = o["day"].to_numpy(np.int64)
        seg = (self.matrix.level(notch, o["tau"].to_numpy(dtype=float))
               + self._index_on(self.g_index, day, bucket_of(notch)) + self._index_on(self.s_index, day, sec))
        off = o["spread"].to_numpy(dtype=float) - seg
        w = o["w"].to_numpy(dtype=float)
        w_fit = w[day < self.fit_end]  # reference weight from training prints only (no look-ahead)
        w_ref = float(np.median(w_fit)) if len(w_fit) else 1.0
        # --- method of moments on training prints: E[(x_j - x_i)^2] = 2 r + q * gap
        fit = o.assign(off=off)[day < self.fit_end].sort_values(["isin", "day"], kind="mergesort")
        same = fit["isin"].to_numpy()[1:] == fit["isin"].to_numpy()[:-1]
        gap = np.diff(fit["day"].to_numpy(np.int64))[same]
        d2 = (np.diff(fit["off"].to_numpy()) ** 2)[same]
        keep = (gap > 0) & (gap <= 180) & (d2 <= np.quantile(d2, 0.98) if len(d2) else True)
        if keep.sum() >= 50:
            slope, icpt = np.polyfit(gap[keep], d2[keep], 1)
        else:
            slope, icpt = 1.0, 50.0
        self.kf_r = float(max(icpt / 2.0, 1.0))
        self.kf_q = float(max(slope, 0.05))
        first = fit.groupby("isin")["off"].first().to_numpy()
        self.kf_p0 = float(max(np.var(first) - self.kf_r, 4.0)) if len(first) > 10 else 400.0
        # --- filter in information-arrival order
        order = np.lexsort((day, o["avail"].to_numpy(np.int64), o["isin"].to_numpy()))
        isin_s = o["isin"].to_numpy()[order]
        xs, ps = np.empty(len(o)), np.empty(len(o))
        cur, x, P, last = None, 0.0, self.kf_p0, 0
        for k, i in enumerate(order):
            if isin_s[k] != cur:
                cur, x, P, last = isin_s[k], 0.0, self.kf_p0, day[i]
            P = P + self.kf_q * max(day[i] - last, 0)
            R = self.kf_r * w_ref / max(w[i], 1e-6)
            g = P / (P + R)
            x = x + g * (off[i] - x)
            P = (1 - g) * P
            last = max(last, day[i])
            xs[i], ps[i] = x, P
        self.obs = o.assign(kf_x=xs, kf_P=ps)

    def _joint(self) -> None:
        """Joint bucket + issuer + bond state-space filter (bondval.joint); training prints set its parameters."""
        o = self.obs
        self.joint = JointFilter.fit(o["avail"].to_numpy(np.int64), bucket_of(o["notch"].to_numpy(dtype=float)),
                                     o["issuer_id"].to_numpy(), o["isin"].to_numpy(), o["resid"].to_numpy(dtype=float),
                                     o["size"].to_numpy(dtype=float), self.fit_end)

    def _index_before(self, arr2d: np.ndarray, days: np.ndarray, col: np.ndarray) -> np.ndarray:
        """Index value at the last calendar day strictly before each day (0 before start)."""
        pos = np.searchsorted(self.calendar, days, side="left") - 1
        out = np.zeros(len(days))
        ok = pos >= 0
        out[ok] = arr2d[pos[ok], col[ok]]
        return out

    def _index_on(self, arr2d: np.ndarray, days: np.ndarray, col: np.ndarray) -> np.ndarray:
        """Index value at the last calendar day on or before each day."""
        pos = np.searchsorted(self.calendar, days, side="right") - 1
        out = np.zeros(len(days))
        ok = pos >= 0
        out[ok] = arr2d[pos[ok], col[ok]]
        return out

    def features(self, isins, days) -> pd.DataFrame:
        """Point-in-time features for valuation queries (isin, day). Uses data before `day`."""
        isins = np.asarray(isins)
        days = np.asarray(days, dtype=np.int64)
        n = len(days)
        bonds = self.md.bonds
        b = self.cft.index_of(isins)
        issuer = bonds["issuer_id"].to_numpy()[b]
        sector = bonds["sector"].to_numpy()[b]
        sec_code = pd.Categorical(sector, categories=self.sectors).codes
        tau = (self.cft.maturity[b] - days) / 365.0
        notch = self.notch_asof(issuer, days)
        bucket = bucket_of(notch)
        f_now = self.matrix.level(notch, tau)
        g_now = self._index_before(self.g_index, days, bucket)
        s_now = self._index_before(self.s_index, days, sec_code)
        segment = f_now + g_now + s_now

        q = pd.DataFrame({"isin": isins, "issuer_id": issuer, "t": days, "qid": np.arange(n)})
        obs = self.obs
        o = obs[["isin", "avail", "day", "spread", "size", "notch", "tau", "kf_x", "kf_P"]].rename(
            columns={"day": "o_day", "spread": "o_spread", "size": "o_size", "notch": "o_notch", "tau": "o_tau"}
        )
        m = pd.merge_asof(
            q.sort_values("t"), o.sort_values("avail"), left_on="t", right_on="avail", by="isin",
            allow_exact_matches=False, direction="backward",
        ).sort_values("qid")
        io = obs[["issuer_id", "avail", "day", "spread", "notch", "tau"]].rename(
            columns={"day": "i_day", "spread": "i_spread", "notch": "i_notch", "tau": "i_tau"}
        )
        mi = pd.merge_asof(
            q.sort_values("t"), io.sort_values("avail"), left_on="t", right_on="avail", by="issuer_id",
            allow_exact_matches=False, direction="backward",
        ).sort_values("qid")

        has_own = m["o_day"].notna().to_numpy()
        o_day = m["o_day"].to_numpy(dtype=float)
        days_since = np.where(has_own, days - o_day, np.nan)
        o_day_i = np.nan_to_num(o_day, nan=0).astype(np.int64)
        move_own = np.where(
            has_own,
            (g_now - self._index_on(self.g_index, o_day_i, bucket)) + (s_now - self._index_on(self.s_index, o_day_i, sec_code)),
            0.0,
        )
        f_then = self.matrix.level(m["o_notch"].to_numpy(dtype=float), m["o_tau"].to_numpy(dtype=float))
        last_adj = m["o_spread"].to_numpy(dtype=float) + (f_now - f_then) + move_own

        has_iss = mi["i_day"].notna().to_numpy()
        i_day = mi["i_day"].to_numpy(dtype=float)
        i_day_i = np.nan_to_num(i_day, nan=0).astype(np.int64)
        move_iss = np.where(
            has_iss,
            (g_now - self._index_on(self.g_index, i_day_i, bucket)) + (s_now - self._index_on(self.s_index, i_day_i, sec_code)),
            0.0,
        )
        f_iss = self.matrix.level(mi["i_notch"].to_numpy(dtype=float), mi["i_tau"].to_numpy(dtype=float))
        iss_adj = mi["i_spread"].to_numpy(dtype=float) - f_iss + f_now + move_iss
        days_since_iss = np.where(has_iss, days - i_day, np.nan)

        use_own = has_own & (days_since <= 180)
        use_iss = ~use_own & has_iss & (days_since_iss <= 90)
        anchor_classic = np.where(use_own, last_adj, np.where(use_iss, iss_adj, segment))
        kf_x = m["kf_x"].to_numpy(dtype=float)
        kf_var = m["kf_P"].to_numpy(dtype=float) + self.kf_q * np.nan_to_num(days_since, nan=0.0)
        kf_sd = np.where(has_own, np.sqrt(np.maximum(kf_var, 0.0)), np.sqrt(self.kf_p0))
        own_value = segment + kf_x if ANCHOR_MODE == "kalman" else last_adj
        kf_minus_last = np.where(has_own, segment + kf_x - last_adj, 0.0)  # filtered vs single-print view
        anchor = np.where(use_own, own_value, np.where(use_iss, iss_adj, segment))
        anchor_kind = np.where(use_own, 0, np.where(use_iss, 1, 2))
        j_mean, j_var = self.joint.query(bucket, issuer, isins, days)

        counts = {w: np.zeros(n) for w in (30, 90, 365)}
        av = obs.groupby("isin")["avail"].apply(lambda s: np.sort(s.to_numpy()))
        for isin_key, rows in pd.Series(np.arange(n)).groupby(isins):
            arr = av.get(isin_key)
            if arr is None:
                continue
            tq = days[rows.to_numpy()]
            hi = np.searchsorted(arr, tq, side="left")
            for w in counts:
                counts[w][rows.to_numpy()] = hi - np.searchsorted(arr, tq - w, side="left")

        gpos = np.searchsorted(self.calendar, days, side="left") - 1
        g_vol = np.zeros(n)
        okp = gpos >= 10
        g_vol[okp] = np.abs(self.g_index[gpos[okp], bucket[okp]] - self.g_index[gpos[okp] - 10, bucket[okp]])

        size = bonds["issue_size_cr"].to_numpy(dtype=float)[b]
        out = pd.DataFrame(
            {
                "isin": isins,
                "day": days,
                "b": b,
                "issuer_id": issuer,
                "sector": sector,
                "notch": notch,
                "bucket": bucket,
                "tau": tau,
                "coupon": bonds["coupon"].to_numpy()[b],
                "log_size": np.log(size),
                "age": (days - self.cft.issue[b]) / 365.0,
                "frequency": bonds["frequency"].to_numpy()[b],
                "sector_code": sec_code,
                "has_own": has_own.astype(int),
                "days_since": days_since,
                "last_spread": m["o_spread"].to_numpy(dtype=float),
                "last_size": m["o_size"].to_numpy(dtype=float),
                "n_obs_30": counts[30],
                "n_obs_90": counts[90],
                "n_obs_365": counts[365],
                "rating_change": np.where(has_own, notch - m["o_notch"].to_numpy(dtype=float), np.nan),
                "f_now": f_now,
                "segment": segment,
                "last_adj": last_adj,
                "iss_adj": iss_adj,
                "iss_spread_raw": mi["i_spread"].to_numpy(dtype=float),
                "iss_tau": mi["i_tau"].to_numpy(dtype=float),
                "f_iss": f_iss,
                "own_offset": own_value - segment,
                "issuer_offset": iss_adj - segment,
                "days_since_issuer": days_since_iss,
                "move_since": move_own,
                "g_level": g_now,
                "s_level": s_now,
                "g_vol": g_vol,
                "anchor": anchor,
                "anchor_classic": anchor_classic,
                "kf_sd": kf_sd,
                "kf_minus_last": kf_minus_last,
                "anchor_kind": anchor_kind,
                "anchor_minus_segment": anchor - segment,
                # rounded to 1e-4 bp: last-bit libm differences between CPUs must not move tree splits
                "ss_dev": np.round(f_now + j_mean - anchor, 4),
                "ss_sd": np.round(np.sqrt(j_var), 4),
                "liq_group": liquidity_group(days_since),
            }
        )
        return out

    def targets(self) -> pd.DataFrame:
        """Model targets: every clean bond-day observation, valued with info before its day."""
        obs = self.obs[self.obs["avail"] == self.obs["day"]]
        obs = obs[obs["day"] >= self.calendar[0]]
        feats = self.features(obs["isin"].to_numpy(), obs["day"].to_numpy())
        feats["target_spread"] = obs["spread"].to_numpy()
        feats["target_size"] = obs["size"].to_numpy()
        return feats
