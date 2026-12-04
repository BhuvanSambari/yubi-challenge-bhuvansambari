**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Bhuvan Sambari
**Institution & Roll Identifier:** VIT | 23BRS1189
**GitHub Repository Link:** https://github.com/BhuvanSambari/yubi-challenge-bhuvansambari
**Target Commit Hash:** `134607909b5a` (code freeze; next commit records only this)

## 1. Problem Definition
Most Indian corporate bonds trade a few times a year, so on most days there is no price. A desk still
needs a daily fair value and an honest statement of uncertainty: a 90% range that contains the realised
value 90% of the time, including for stale bonds, unseen issuers and after shocks. True values of illiquid
bonds are unobservable, so I evaluate on a simulated Indian market with hidden fair values.

## 2. Solution Approach with Use Case
A risk analyst marking a portfolio:
1. Drops CSVs (bonds, trades, G-sec curve, ratings) into a folder; bad rows are rejected with reasons.
2. Runs `make run DATA=folder`; gets a clean price, spread, DV01 and 50–99% ranges per bond plus flags
   (`stale`, `no_own_trades`).
3. Wide range = mark with caution; `bondval value --isin X` explains the anchor.

Trade-offs: model **spreads** (rates and credit separated); learn a **residual on a rule-based anchor**
(trees cannot extrapolate levels); **conformal** ranges (distribution-free guarantee) instead of assumed normal errors.

## 3. User Interface Design
CLI plus a self-contained `report.html` (calibration, liquidity, baselines, stress charts).
Input errors give one line and exit code 2, not a traceback.

## 4. System Architecture & Technical Approach
CSV → validation → pricing → market state → point-in-time features → models → conformal → price ranges.
* **Pricing:** SEBI Act/Act (29-Feb rule), holiday rules, XIRR yield; vectorised Newton with Brent fallback;
  QuantLib parity 1e-9.
* **Curve:** daily Nelson-Siegel-Svensson; spread = yield − curve(τ).
* **Market state:** robust daily indices per rating bucket/sector; bad-print screen (150 bp vs peers,
  released only on peer confirmation).
* **Models:** LightGBM (fast, deterministic, categorical support) for residual and difficulty σ̂, trained on
  disjoint windows. With too little history it degrades to anchor-only; coverage stays calibrated.
* **Ranges:** score (y−μ̂)/σ̂; split-conformal quantiles per liquidity group, asymmetric, finite-sample
  corrected, nested; adaptive conformal (ACI) under drift.

## 5. Invariants, Concurrency & Edge Conditions
Tested (57 tests): no look-ahead (bit-exact); ranges ordered, nested, finite, contain the point; price
positive, decreasing, convex in yield (Hypothesis); +50 bp input shift ⇒ +50 bp output; same output for
shuffled input and fixed seed; engine never imports the simulator. Concurrency: fixed thread counts and a
solver that freezes converged rows make results independent of batch composition and threading.
Edge/adversarial: fat-finger and manipulative prints (a 0.2 cr print 250 bp off moves value < 2 bp),
zero-coupon, stubs, leap years, unknown ISINs, callables/floaters rejected, missing columns, small markets.

## 6. Empirical Benchmarks & Performance Metrics
Only worlds unused in development (dev = seed 42).

| Sample market (seed 2026), test window | Model | Best baseline |
|---|---|---|
| Spread MAE | **11.6 bp** | 15.5 bp |
| 90% coverage / width | **0.896 / 49.5 bp** | 0.892 / 61.9 bp |
| 99% coverage | 0.993 | 0.991 |
| Interval score (90%) | **62.7** | 81.8 |

* Gain 3.4–4.3 bp (day-block bootstrap 95%); Diebold-Mariano p = 4e-47.
* Stale bonds 15.8 bp / 0.93; unseen issuers 0.87; bad-print screen 15/15 caught, 1 false alarm in 10,053.
* Seeds 101–105: MAE 10.9–11.6 vs 14.1–14.7. Sector crash: static 0.77, ACI 0.90. 37/40 pass bars
  (misses: seed 105 worst group 0.84; regime-switch static 0.83, ACI 0.90).
* vs 6 alternatives (`docs/EVALUATION.md`): lowest MAE (linear 12.1, no-anchor 19.3); best worst-group
  coverage (≥ 0.80 vs 0.65 constant-width); CQR ~2% better interval score.
* 10.4k bonds/s batch; 24 ms single bond; ~7 s end to end; cold build+run 35 s (GitHub CI).
* Environment: AMD Ryzen 7 5800HS (16 threads), 15 GB, Python 3.13.18, Docker 29, 4 OpenMP threads.
  Data: 900 bonds, 220 issuers, 2 years, ~10k trades.

## 7. Trade-Off Analysis & Scalability Limits
* Simulator measures calibration against truth but encodes my assumptions; real NSE/FBIL CSVs load unchanged.
* Ranges target traded prices (including print noise), so they over-cover the noise-free value (0.945 at 90%).
* Static conformal: guaranteed under exchangeability; ACI tracks shocks.
* Small residual bias (+1.5 bp) from under-reacting to trends; weekends-only holidays; no callables.
* 10× scale: per-day index loop and feature joins dominate, then retraining. Remedy: incremental daily
  state, a feature store, warm-started boosting, online recalibration.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). Full log: `docs/AI_AUDIT_LOG.md`.
1. Wrong QuantLib `duration` overload: crashed; fixed.
2. One global column-alias table: `ratings.csv` lost `date`; aliases scoped per file.
3. **Newton solver kept iterating converged rows**, so results depended on batch composition (~1e-11 bp).
   My no-look-ahead test caught it; fix: freeze converged rows.
4. `hasattr(df, "to_markdown")` did not catch missing `tabulate`; replaced with a plain writer.
