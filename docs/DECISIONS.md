# Design decisions

Short records of each decision, the alternatives, and why. Use this to defend the design.

## D1. Evaluate on a simulated market with hidden true values
**Why:** an illiquid bond has no observable "true price", so on real data you can never test whether a
90% range contains the truth 90% of the time. The simulator gives every bond-day a hidden fair value while
the engine sees only what a desk sees (terms, ratings, G-sec curve, sparse noisy prints).
**Guard against grading our own homework:** the engine never imports the simulator (AST test); development
used seed 42 only; reported numbers use seeds 2026, 101–105 and three "sealed" market types (regime
switching, fat tails, wide spreads) that were not run until the end; the evaluation protocol and pass bars
were written before the first evaluation (`config/evaluation.toml`).
**Limitation:** a simulator encodes our assumptions. The input contract is plain CSV so real data
(NSE/BSE trade reports, FBIL/CCIL curves) can be dropped in unchanged.

## D2. Model the credit spread, not the price
Rates and credit move for different reasons. Spreads over a daily NSS G-sec curve remove the rates
component; price is reconstructed exactly. Evidence: a +150 bp rate shock leaves coverage unchanged (0.888).

## D3. Indian market conventions (SEBI)
* Actual/Actual day count; a 29 February inside the one-year period makes the whole year 366 days
  (circular CIR/IMD/DF-1/122/2016). One-year periods are anchored on maturity anniversaries.
* Coupon on a holiday paid next business day; redemption on a holiday paid the previous business day.
* Yield/price uses scheduled (unadjusted) due dates (SEBI RFQ circular, May 2025), XIRR-style annual
  compounding on Actual/365.
* Tests: hand-worked SEBI cases; QuantLib parity for discounting, duration and yield inversion (QuantLib
  does not implement SEBI's leap rule, so parity is checked only where conventions coincide).
* Simplification: weekends only as holidays; plug an NSE holiday list into `conventions.py` for production.

## D4. Anchor + learned residual (not a raw spread model)
Gradient-boosted trees cannot extrapolate: after a +200 bp sector blow-out, a tree trained on calm data
would cap its predictions. The anchor (last trade + market move, else issuer, else segment) carries the
level; LightGBM learns only the correction. This also makes the model explainable: every valuation reports
which anchor it used.

## D5. Two training windows, then refit
The scale model needs honest out-of-sample errors, so the point model is first trained on window A and the
scale model on its errors in window B. The final point model is refit on A+B (more market regimes; cut
out-of-time bias from 4.7 to 4.1 bp on the dev world). Conformal calibration happens on a later window, so
the coverage guarantee is unaffected by the refit.
Grace condition: below 200/100 training targets the trees would overfit, so the engine switches to
anchor-only (difficulty = typical anchor error per liquidity group). Conformal calibration is model-agnostic,
so coverage stays valid; only width suffers (tested on a 70-bond market).

## D6. Conformal design
* **Normalised scores** (error / predicted difficulty) give narrow ranges for liquid bonds and wide ones for
  stale bonds: 39 bp vs 69 bp average 90% width.
* **Mondrian by liquidity group** (days since the bond's own last trade: ≤7, ≤30, ≤120, >120 or never):
  coverage is targeted per group, not just on average. Groups under 80 points are pooled with a neighbour.
* **Asymmetric tails**: spreads blow out more than they collapse.
* **Nested by construction** + a monotone pass: 80% ⊂ 90% ⊂ 95% ⊂ 99% always (tested).
* **Finite-sample correction**: k = ceil((n+1)(1−α/2)); if n is too small for 99%, fall back to the pooled
  distribution instead of returning an infinite range.
* **Adaptive (ACI)** for streaming use: plain split conformal assumes the future looks like the past. After
  the NBFC crash static coverage fell to 0.75; ACI held 0.90 (worst 5-day window 0.75 vs 0.47).

## D7. Bad-print screen with confirmation
A print more than 150 bp away from its rating/sector peers over the previous 20 days is quarantined. It is
released only if another bond in the same sector moves the same way within 5 days (a real market move),
and only from that day onward (no look-ahead). Result on the sample, scored against hidden labels in
`metrics.json`: 15/15 bad prints caught, 1 false alarm in 10,053 clean prints (the cost of the confirmation
rule: a genuine lone move waits for a peer). A 0.2 crore fake print 250 bp off-market moves the valuation
< 2 bp (test).

## D8. Statistics that respect dependence
Errors on the same day share market moves. Confidence intervals resample whole days (block bootstrap); model
comparison uses Diebold-Mariano on daily mean losses with Newey-West variance. A plain binomial test would
overstate certainty.

## D9. Lean, reproducible build
The PDF's 3 minutes include the build. Runtime image = numpy, pandas, scipy, LightGBM only; charts are
hand-written SVG (removing matplotlib cut ~25 MB of downloads). QuantLib, MAPIE and scikit-learn live only
in the test image. Exact pins, `uv.lock`, nothing newer than 2026-11-20, base images pinned by digest,
LightGBM deterministic mode with fixed threads, Newton solver that freezes converged rows (results never
depend on batch composition). Same numbers locally and in Docker.

## D10. What we would do next (production)
Real data adapters (NSE/BSE trade reports, FBIL/CCIL curves, rating-agency feeds); NSE holiday calendar;
callable/put-able bonds via option-adjusted spreads; learned bond-similarity neighbours instead of
rating×sector segments; online daily re-training to remove the remaining under-reaction to persistent
trends (bias +0.6 bp on the sample even after the online correction); a service with model registry and drift monitoring.

## D11. Benchmarked against alternatives, and not re-tuned on the test worlds
`make benchmark` swaps one design choice at a time (no anchor, linear correction, no refit; Gaussian,
plain, normalised and quantile-regression (CQR) ranges, symmetric tails) on 6 unseen worlds. Ours has the
lowest point error and the best worst-group coverage; CQR is ~1–2% better on interval score on unseen worlds,
while ours was better on the development world. Switching after seeing test results would be tuning on the
test set, so the method stays and the result is reported as found. Details: `docs/EVALUATION.md`.

## D12. Second round: online bias correction, Kalman history, shrunk tails (champion vs challenger)
To avoid overfitting to the worlds already reported, every idea was tried on **new development worlds**
(seeds 50–54, a sector crash, a regime switch), then frozen and compared with the previous version once on
**12 sealed worlds** generated afterwards (`docs/EVALUATION.md`, 3b). MAE 12.45 → 11.86 bp, better in 12/12.
* **Online bias correction** (`online.py`). The residual model under-reacts to persistent drifts, so errors
  lean one way for weeks. Each day's estimate adds 0.5 × the exponentially weighted mean error of prints
  on *strictly earlier* days (half-life 10 days, one global correction). Per-bucket corrections and full
  strength (1.0) were worse on the development worlds; full strength over-corrected after a sector crash.
* **Kalman local-level filter per bond** on the bond's offset from its segment. Noise variances come from
  training prints only (method of moments on consecutive-print differences). Used as two features
  (filter uncertainty; filtered value minus last trade), not as the anchor: as the anchor it was worse
  (12.38 vs 12.18 bp on development worlds). The scale model does not see them: they cost worst-group coverage.
* **Shrunk tails.** Each asymmetric tail quantile is blended toward the symmetric |score| quantile with
  weight m/(m+5), where m is the expected number of scores beyond it. Fixes noisy 95/99% tails in small groups.
* **Adaptive ranges in the output.** The ACI-tuned levels at the end of the test window are written as
  `*_adaptive` columns next to the static ranges.
* **Dropped:** trade-size weights, a ridge/LightGBM blend, per-group ACI trackers (worse worst-5-day
  coverage) and time-weighted calibration. None helped on the development worlds.
* **Cost:** static coverage after a sector crash fell 0.77 → 0.76 and in a liquidity drought 0.89 → 0.88;
  adaptive coverage is unchanged.

## D13. Third round: joint state-space filter features and volatility-scaled ranges
Same discipline as D12: chosen on development worlds only (seed 42, seeds 50–56, the four stress
scenarios on seed 42), acceptance rules written down before the sealed run, then one comparison on
**12 fresh sealed worlds** (seeds 901–912; `docs/EVALUATION.md`, 3c).
* **Joint state-space filter** (`joint.py`). The per-bond Kalman filter learns only from the bond's own
  prints. This filter shares information: residual over the spread matrix = rating-bucket random walk +
  issuer Ornstein-Uhlenbeck premium + bond Ornstein-Uhlenbeck basis + size-dependent noise, updated in
  information-arrival order, so a print in one bond moves its silent siblings and its bucket.
  Hyper-parameters maximise the likelihood of training-print innovations (small grid). Used as two
  LightGBM features (filtered value minus anchor; filtered sd), not as the estimate: development MAE
  12.94 → 11.95 bp (better in 8/8); the filter alone (12.46) was worse after a sector crash.
* **Volatility-scaled ranges** (`online.py`, `OnlineScale`). Narrower ranges were hit harder by sudden
  shocks (first sealed attempt, seeds 801–812: crash coverage −0.020, failing the pre-set rule by 0.0001,
  so it was not merged). Sigma is now multiplied by sqrt(EWMA of squared standardised errors on strictly
  earlier days), clipped to [0.5, 4] in variance; conformal scores are calibrated with the multiplier
  included. Development worlds: worst shock coverage 0.77 → 0.88 at a 0.5% wider calm-market interval
  score. Half-life 20 days (5/10/40 tried; 20 tied best on worst-case shock coverage, better shock score).
* **Sealed result (12 worlds):** MAE 12.30 → 11.09 bp (better in 12/12, Diebold-Mariano p < 0.05 in 12),
  90% coverage 0.889 → 0.908, worst group 0.857 → 0.878, interval score 73.8 → 67.2, sector-crash
  coverage 0.79 → 0.89. **Cost:** about 2 s more per run; in one of the 12 worlds the worst liquidity
  group fell 0.86 → 0.83 (lower in 4 of 12 worlds).
* **Reproducibility across CPUs:** trade spreads and the two filter features are rounded to 1e-4 bp
  (far below print noise). Without it, last-bit differences in vectorised `exp`/`pow` (AVX2 vs AVX-512)
  moved LightGBM splits: coverage 0.912 on my laptop vs 0.901 on a GitHub runner. Checked by hashing 16
  intermediate arrays on my AMD Ryzen and on Intel Xeon and two AMD EPYC runners: all identical.
  ARM64 (CI runner) uses different `libm`/SIMD code, so its results differ slightly (MAE 10.06 vs 10.03 bp,
  coverage 0.904 vs 0.909) but pass every bar; making ARM bit-identical would need rounding inside the
  curve and yield solvers, which I judged not worth the risk before the deadline.
