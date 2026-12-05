**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Bhuvan Sambari
**Institution & Roll Identifier:** VIT | 23BRS1189
**GitHub Repository Link:** https://github.com/BhuvanSambari/yubi-challenge-bhuvansambari
**Target Commit Hash:** `202916e` (this commit)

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
(trees cannot extrapolate levels); **conformal** ranges (distribution-free) instead of assumed normal errors.

## 3. User Interface Design
CLI plus a self-contained `report.html` (calibration, liquidity, baselines, stress). Input errors: one line,
exit code 2.

## 4. System Architecture & Technical Approach
CSV → validation → pricing → market state → features → models → conformal → price ranges.
* **Pricing:** SEBI Act/Act (29-Feb rule), holiday rules, XIRR yield; vectorised Newton with Brent fallback;
  QuantLib parity 1e-9.
* **Curve:** daily Nelson-Siegel-Svensson; spread = yield − curve(τ).
* **Market state:** robust daily indices per rating bucket/sector; bad-print screen (150 bp vs peers,
  released only on peer confirmation).
* **Models:** LightGBM (fast, deterministic) for residual and difficulty σ̂, on disjoint windows; anchor-only
  fallback for short histories.
* **State-space features:** per-bond Kalman filter; joint filter (rating-bucket factor + issuer + bond
  states) so a sibling's print informs a silent bond.
* **Online correction:** + 0.5 × decayed mean error of strictly earlier days; σ̂ × volatility factor.
* **Ranges:** score (y−μ̂)/σ̂; split-conformal quantiles per liquidity group, asymmetric (small tails shrunk),
  finite-sample corrected, nested; adaptive conformal (ACI) under drift.

## 5. Invariants, Concurrency & Edge Conditions
Tested (88 tests): no look-ahead (bit-exact); ranges ordered, nested, finite, contain the point; price
positive, decreasing, convex in yield (Hypothesis); +50 bp input shift ⇒ +50 bp output; same output for
shuffled input and fixed seed; engine never imports the simulator. Concurrency: fixed threads and a solver
that freezes converged rows make results independent of batching.
Edge/adversarial: manipulative prints (0.2 cr, 250 bp off: value moves < 2 bp), zero-coupon, stubs, leap
years, unknown ISINs, callables rejected, messy real-world CSVs (DD-MM-YYYY, `CRISIL AA+`), small markets, paths with spaces.

## 6. Empirical Benchmarks & Performance Metrics
Only worlds unused in development.

| Sample market (seed 2026), test window | Model | Best baseline |
|---|---|---|
| Spread MAE | **10.0 bp** | 15.5 bp |
| 90% coverage / width | **0.912 / 44.2 bp** | 0.894 / 61.8 bp |
| 99% coverage | 0.993 | 0.991 |
| Interval score (90%) | **54.6** | 81.6 |

* Gain 5.0–5.9 bp (day-block bootstrap 95%); Diebold-Mariano p = 7e-81.
* Very stale bonds 12.0 bp / 0.94; unseen issuers 0.88; bad-print screen 15/15 caught, 1 false alarm in 10,053.
* Seeds 101–105: MAE 9.4–10.2 vs 14.1–14.7; 39/40 pass bars (wide-spread worst group 0.84). Sector crash: static 0.85, ACI 0.91.
* Round 3 vs round 2, 12 fresh sealed worlds: MAE 12.30 → 11.10 (better in 12/12), interval score
  73.8 → 67.0, coverage 0.89 → 0.91 (rules fixed beforehand).
* vs alternatives: no-anchor 18.9; linear correction ties LightGBM (10.3 vs 10.4); CQR 2% better
  interval score.
* 7.4k bonds/s batch; 31 ms single bond; ~11 s end to end; cold build+run ~35 s (GitHub CI).
* AMD Ryzen 7 5800HS, Python 3.13.18, Docker 29, 4 threads; 900 bonds, 2 years, ~10k trades.
* 3× market (2,700 bonds, 29k trades): 22 s end to end, coverage 0.896.

## 7. Trade-Off Analysis & Scalability Limits
* The simulator gives ground truth but encodes my assumptions; real NSE/FBIL CSVs load unchanged.
* Ranges target traded prices (with print noise), so they over-cover the true value (0.97 at 90%).
* Static conformal assumes exchangeability; ACI tracks shocks.
* Weekends-only holidays; no callables.
* 10× scale: per-day index loop and feature joins dominate. Remedy: incremental state, feature store,
  warm-started boosting.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). Full log: `docs/AI_AUDIT_LOG.md`.
1. Wrong QuantLib `duration` overload (crashed).
2. One global column-alias table: `ratings.csv` lost `date`; aliases now per file.
3. **Newton solver kept iterating converged rows** (batch-dependent results); my no-look-ahead test caught it.
4. A `hasattr` check missed the optional `tabulate` package (crash).
5. Kalman noise scale used future prints (look-ahead); the no-look-ahead test caught it.
