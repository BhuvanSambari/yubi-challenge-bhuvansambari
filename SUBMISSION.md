**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Bhuvan Sambari
**Institution & Roll Identifier:** VIT | 23BRS1189
**GitHub Repository Link:** https://github.com/BhuvanSambari/yubi-challenge-bhuvansambari
**Target Commit Hash:** `c83617442db9` (code freeze; next commit records only this)

## 1. Problem Definition
Most Indian corporate bonds trade a few times a year. A desk still needs a daily fair value and an honest
90% range that contains the realised value 90% of the time, including for stale bonds, unseen issuers and
after shocks. True values are unobservable, so I evaluate on a simulated Indian market with hidden fair values.

## 2. Solution Approach with Use Case
A risk analyst marking a portfolio:
1. Drops CSVs (bonds, trades, G-sec curve, ratings) into a folder; bad rows are rejected.
2. Runs `make run DATA=folder`; gets a clean price, spread, DV01 and 50–99% ranges per bond plus flags
   (`stale`, `no_own_trades`).
3. Wide range = caution; `bondval value --isin X` explains it.

Trade-offs: model **spreads** (rates and credit separated); learn a **residual on a rule-based anchor**
(trees cannot extrapolate levels); **conformal** ranges (distribution-free guarantee) instead of assumed normal errors.

## 3. User Interface Design
CLI plus a self-contained `report.html` (calibration, liquidity, baselines, stress). Input errors: one line,
exit code 2.

## 4. System Architecture & Technical Approach
CSV → validation → pricing → market state → point-in-time features → models → conformal → price ranges.
* **Pricing:** SEBI Act/Act (29-Feb rule), holiday rules, XIRR yield; vectorised Newton with Brent fallback;
  QuantLib parity 1e-9.
* **Curve:** daily Nelson-Siegel-Svensson; spread = yield − curve(τ).
* **Market state:** robust daily indices per rating bucket/sector; bad-print screen (150 bp vs peers,
  released only on peer confirmation).
* **Models:** LightGBM (fast, deterministic) for residual and difficulty σ̂, on disjoint windows; anchor-only
  fallback for short histories.
* **Online correction:** + 0.5 × decayed mean error of prints on strictly earlier days; per-bond Kalman
  filter features (staleness, noise).
* **Ranges:** score (y−μ̂)/σ̂; split-conformal quantiles per liquidity group, asymmetric (small tails shrunk),
  finite-sample corrected, nested; adaptive conformal (ACI) under drift.

## 5. Invariants, Concurrency & Edge Conditions
Tested (66 tests): no look-ahead (bit-exact); ranges ordered, nested, finite, contain the point; price
positive, decreasing, convex in yield (Hypothesis); +50 bp input shift ⇒ +50 bp output; same output for
shuffled input and fixed seed; engine never imports the simulator. Concurrency: fixed threads and a solver
that freezes converged rows make results independent of batching.
Edge/adversarial: manipulative prints (0.2 cr, 250 bp off: value moves < 2 bp), zero-coupon, stubs, leap
years, unknown ISINs, callables rejected, missing columns, small markets.

## 6. Empirical Benchmarks & Performance Metrics
Only worlds unused in development (dev = seed 42).

| Sample market (seed 2026), test window | Model | Best baseline |
|---|---|---|
| Spread MAE | **11.3 bp** | 15.5 bp |
| 90% coverage / width | **0.903 / 48.0 bp** | 0.894 / 61.8 bp |
| 99% coverage | 0.993 | 0.991 |
| Interval score (90%) | **60.1** | 81.6 |

* Gain 3.8–4.6 bp (day-block bootstrap 95%); Diebold-Mariano p = 8e-57.
* Very stale bonds 15.5 bp / 0.91; unseen issuers 0.88; bad-print screen 15/15 caught, 1 false alarm in 10,053.
* Seeds 101–105: MAE 10.4–11.2 vs 14.1–14.7. Sector crash: static 0.76, ACI 0.90. 38/40 pass bars
  (misses: regime-switch static 0.85, worst group 0.81; ACI 0.90).
* Second round vs first version on 12 sealed worlds: MAE 12.45 → 11.86 (better in 12/12), interval
  score 74.3 → 71.8, same coverage.
* vs alternatives (`docs/EVALUATION.md`): lowest MAE (11.5; linear 11.6, close; no-anchor 19.4); best
  worst-world group coverage (0.81 vs 0.66 constant-width); CQR ~1% better interval score.
* 7.8k bonds/s batch; 27 ms single bond; ~9 s end to end; cold build+run 35 s (GitHub CI).
* AMD Ryzen 7 5800HS, 15 GB, Python 3.13.18, Docker 29, 4 threads; 900 bonds, 2 years, ~10k trades.

## 7. Trade-Off Analysis & Scalability Limits
* The simulator gives ground truth but encodes my assumptions; real NSE/FBIL CSVs load unchanged.
* Ranges target traded prices (with print noise), so they over-cover the true value (0.945 at 90%).
* Static conformal assumes exchangeability; ACI tracks shocks.
* Small residual bias (+0.6 bp) from under-reacting to trends; weekends-only holidays; no callables.
* 10× scale: per-day index loop and feature joins dominate. Remedy: incremental daily state, feature
  store, warm-started boosting.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). Full log: `docs/AI_AUDIT_LOG.md`.
1. Wrong QuantLib `duration` overload: crashed; fixed.
2. One global column-alias table: `ratings.csv` lost `date`; aliases now per file.
3. **Newton solver kept iterating converged rows** (batch-dependent results); my no-look-ahead test caught it.
4. `hasattr(df, "to_markdown")` did not catch missing `tabulate`; replaced with a plain writer.
5. Kalman noise scale used a median over future prints (look-ahead); the no-look-ahead test caught it.
