# Yubi Engineering Campus Challenge: Submission

* **Name:** Bhuvan Sambari
* **Roll number:** `<ROLL NUMBER>`
* **Problem:** 2, Illiquid Asset Valuation & Uncertainty Calibration
* **Repository:** https://github.com/BhuvanSambari/yubi-challenge-bhuvansambari
* **Final commit SHA:** `<SHA>`

## 1. Problem Definition
Most Indian corporate bonds rarely trade. Each bond needs a daily fair value plus an honest range: the 90%
range should contain the true value about 90% of the time, including for bonds that have not traded for months and after shocks. True
values of illiquid bonds are unobservable, so I test against a simulated Indian market with hidden fair values.

## 2. Solution Approach
* **Pricing core:** SEBI conventions (Act/Act with the 29-Feb rule, holiday rules, XIRR yield,
  unadjusted dates), checked against QuantLib on 80 golden cases at 1e-9.
* **Spreads, not prices:** credit spread over a daily Nelson-Siegel-Svensson G-sec curve.
* **Anchor + residual:** the anchor is the last trade plus the market move since then (taken from a robust
  rating/sector index), falling back to the issuer and then the segment. LightGBM learns only the correction, so
  unseen levels are handled.
* **Ranges:** a second model predicts how hard each bond is to value. Split conformal runs on
  normalised, asymmetric scores, per liquidity group, with the finite-sample correction. Ranges are nested
  across 50–99%. Adaptive conformal (ACI) re-tunes the ranges in streaming use.
* **Bad-print screen:** off-market prints are quarantined unless a peer confirms the move.

## 3. User Interface
`make run` builds, fits, evaluates and writes `reports/report.html` (self-contained), `valuations.csv`
and `metrics.json`. `make run SEED=n` runs the same on a new market. `bondval value --isin X` explains one
bond. Bad input rows are rejected with reasons, and a missing file gives a one-line error with exit code 2.

## 4. System Architecture
CSV inputs → validation → pricing/curve → market state (screen, indices) → point-in-time features →
LightGBM point and scale models → Mondrian conformal → spread range mapped to a price range. The engine never imports
the simulator (enforced by a test). Docker images are pinned by digest,
`uv.lock` is used, and dependencies are frozen at 2026-11-20.

## 5. Invariants
Tested on every run:
* no look-ahead (future data changes nothing in the past, bit-exact);
* ranges ordered, nested and finite, with the point inside;
* price falls with yield and is convex (Hypothesis);
* a tiny fake print 250 bp off-market moves the value by less than 2 bp;
* identical output for the same seed and for shuffled input;
* a +50 bp shift of all spreads moves the output by +50 bp. 54 tests in total.

## 6. Empirical Benchmarks
Reported on worlds never used during development (dev world = seed 42).

| Sample market, test window | Model | Best baseline |
|---|---|---|
| Spread MAE | **11.6 bp** | 15.5 bp |
| 90% coverage / width | **0.896 / 49.5 bp** | 0.892 / 61.9 bp |
| 99% coverage | 0.993 | 0.988 |
| Interval score | **62.7** | 81.8 |

Other results:
* MAE gain of 3.4–4.3 bp (day-block bootstrap 95%), Diebold-Mariano p < 1e-15.
* Stale bonds: 15.8 bp MAE, 0.93 coverage.
* Unseen issuers: 0.87 coverage.
* Seeds 101–105: MAE 10.9–11.6 vs 14.1–14.7.
* Stress (sector crash): static coverage 0.77, ACI 0.90.
* All pass bars together: 37 of 40 across 8 worlds. Seed 105 had a worst group of 0.84, and regime-switch static coverage was 0.83 (0.90 with ACI).
* Speed: 10k bonds/s in batch; 24 ms for a single bond; about 10 s end to end.
* Environment: 16-core x86-64, 15 GB RAM, Python 3.13.

## 7. Trade-Off Analysis
* **Simulator vs real data:** a simulator is the only way to measure calibration against truth, but it reflects my
  own assumptions. The CSV contract accepts real NSE/FBIL data unchanged.
* **Static vs adaptive conformal:** static has a guarantee under exchangeability, while ACI keeps up with shocks. I report both.
* **Out of scope:** callables, floaters and holidays beyond weekends; these are rejected or documented.
* **At 10× scale:** the per-day index loop and feature construction become the bottleneck, followed by re-training. The next steps
  would be incremental daily state, a feature store and online re-calibration.

## 8. AI Assistance Audit Log
I used Claude Code throughout. Full log: `docs/AI_AUDIT_LOG.md`.
1. Wrong QuantLib `duration` overload; the script crashed and was fixed.
2. A global column-alias table made `ratings.csv` lose its `date` column; aliases were scoped per file.
3. **The AI's Newton solver kept iterating rows that had already converged**, so results depended on which other bonds were
   in the batch (about 1e-11 bp). My no-look-ahead test caught it. Fix: freeze converged rows.
4. A `hasattr(df, "to_markdown")` guard did not catch the missing `tabulate` dependency; it was replaced with a plain table writer.
