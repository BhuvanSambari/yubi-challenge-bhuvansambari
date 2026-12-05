# How the system is evaluated

## 1. The protocol (why the numbers can be trusted)

* **Ground truth.** Real illiquid bonds have no observable true price, so every result is measured on a
  simulated Indian market where the true value of every bond on every day is known but hidden from the engine.
* **Time-ordered splits** (`config/evaluation.toml`): warm-up → train A → train B → calibration → **test**.
  The test window is the last ~22% of days and is never touched while fitting.
* **Unseen issuers.** 15% of issuers are removed from all training; their bonds appear only in the test window.
* **No tuning on test data.** All design decisions were made on the development world (seed 42). Reported
  numbers come from worlds generated afterwards (sample seed 2026, seeds 101–105, three "sealed" world types).
* **Pre-registered pass bars.** Written before the first evaluation; a failure is reported, not hidden.

## 2. The metrics

### Point estimate (how close is the fair value?)
| Metric | Meaning | Good |
|---|---|---|
| MAE (bp) | average absolute spread error; 1 bp ≈ ₹0.04 per ₹100 for a 4-year bond | lower |
| RMSE (bp) | punishes large misses more | lower |
| Bias (bp) | average signed error; non-zero = systematically too high/low | ≈ 0 |
| Diebold-Mariano p | is model A's lower error real or luck? Compares daily mean losses, corrects for days being correlated | < 0.05 |
| Bootstrap CI | resamples whole days to give a 95% range for MAE and for the improvement | excludes 0 |

### Confidence ranges (are the stated uncertainties honest?)
| Metric | Meaning | Good |
|---|---|---|
| Coverage at level L | share of realised values inside the L% range | ≈ L (0.90 for 90%) |
| Worst-group coverage | coverage of the worst liquidity group (fresh / recent / stale / very stale) | close to L; a method can hit 0.90 on average while failing stale bonds |
| Width (bp) | how wide the range is | narrower, *at the same coverage* |
| Interval score (Winkler) | width + penalty (2/α × distance) for every miss: one number that rewards narrow ranges and punishes misses | lower |
| CRPS | quality of the whole predicted distribution, not one level | lower |
| Width–error Spearman | do wide ranges actually mark the hard bonds? | > 0 |
| Calibration curve | coverage at 11 levels from 10% to 99%; the line should hug the diagonal | on the diagonal |

### Robustness and engineering
| Check | How |
|---|---|
| Shocks | `make stress`: rate shock, sector crash, downgrade wave, liquidity drought; static vs adaptive coverage, worst 5-day coverage, days to recover |
| Generalisation | `make full`: 5 new seeds + regime-switch, fat-tail, wide-spread worlds |
| Bad prints | screen scored against hidden fat-finger labels (caught / false alarms) |
| Invariants | 83 automated tests (no look-ahead, nesting, determinism, metamorphic shift, QuantLib parity…) |
| Speed | batch bonds/second, single-bond p50/p99 latency, end-to-end time, cold build + run time |

## 3. Benchmark against alternative algorithms (`make benchmark`)

Mean over 6 unseen worlds. Every method uses the same splits; range methods share the same point estimate,
so only the range method differs. Full tables: `reports/benchmark/benchmark.md`.

**Point estimate**

| Method | MAE | Stale-bond MAE | Ours significantly better in |
|---|---|---|---|
| Rule-based anchor only (strong desk baseline) | 15.9 | 17.3 | 6 / 6 worlds |
| LightGBM on spread level, no anchor | 19.4 | 22.0 | 6 / 6 |
| Linear (ridge) correction of the anchor | 11.6 | 13.3 | 1 / 6 |
| Ours without the A+B refit | 11.7 | 13.5 | 4 / 6 |
| Ours without the online bias correction | 11.6 | 13.4 | 3 / 6 |
| **Ours** | **11.5** | **13.2** | – |

Reading: the anchor is the key design choice (dropping it costs 8 bp; trees cannot extrapolate levels).
The learned correction adds ~4.4 bp over the anchor. Almost all of that is already captured by a linear
correction: LightGBM is ahead on average but significantly better in only 1 of 6 worlds. The online bias
correction removes about half of the residual bias (+0.6 → +0.3 bp) and is significant in 3 of 6 worlds.

**Confidence ranges (90%)**

| Method | Coverage | Worst group (mean / worst world) | Width | Interval score |
|---|---|---|---|---|
| Gaussian, constant width | 0.904 | 0.793 / **0.667** | 48.4 | 64.9 |
| Gaussian with difficulty model | 0.905 | 0.882 / 0.782 | 50.5 | 64.9 |
| Split conformal, absolute residual | 0.899 | 0.786 / **0.663** | 47.6 | 65.0 |
| Normalised conformal | 0.899 | 0.876 / 0.794 | 49.4 | 64.5 |
| CQR (Romano et al. 2019) | 0.896 | 0.867 / 0.807 | 48.2 | **64.3** |
| Ours, symmetric tails (ablation) | 0.902 | 0.872 / 0.794 | 50.5 | 65.1 |
| **Ours** (normalised, Mondrian, asymmetric, shrunk tails) | 0.903 | 0.879 / **0.811** | 50.7 | 65.0 |

Reading, honestly:
* Every calibrated method hits ~0.90 on average; the **difference is in the worst case**. Constant-width
  methods give stale bonds only 66% coverage in the hardest world. Ours has the best worst-group coverage
  in the worst world (0.81) and close to the best on average.
* On interval score all methods are within ~1%; CQR is slightly better on unseen worlds. I did **not**
  switch methods after seeing test results, because that is tuning on the test set. CQR (or a CQR +
  Mondrian hybrid) is the first thing I would try next, validated on fresh worlds.
* At 95% the asymmetric tails are noisier (each tail uses half the scores): interval score 78.2 vs 76.0 for
  CQR. Shrinking small tails toward the symmetric quantile narrowed this gap.

## 3b. Second-round improvements: champion vs challenger

After the first submission I tried improvements on **new development worlds** (seeds 50–54, a sector crash
and a regime switch), kept only what helped there, froze the result, and then ran the old version
(champion) and the new one (challenger) once on **12 sealed worlds** (seeds 401–410, a sector crash, a
regime switch) generated afterwards.

| Sealed worlds (mean of 12) | Champion | Challenger |
|---|---|---|
| Spread MAE | 12.45 | **11.86** (better in 12 / 12, Diebold-Mariano p < 0.05) |
| Stale-bond MAE | 14.41 | **13.73** |
| MAE vs hidden true value | 12.56 | **11.87** |
| 90% coverage / worst group | 0.888 / 0.853 | 0.888 / **0.857** |
| 90% width | 50.8 | **48.8** |
| Interval score 90% / 95% | 74.3 / 93.3 | **71.8 / 89.7** |
| Adaptive (ACI) 90% coverage | 0.901 | 0.901 |

Kept: online bias correction; Kalman-filter history features; shrunk asymmetric tails. Tried and dropped on
the development worlds: trade-size weights, a ridge/LightGBM blend, per-group ACI trackers and
time-weighted calibration (`docs/DECISIONS.md`, D12).

Not everything improved. Stress scenarios (`make stress`): static 90% coverage after a sector crash 0.76
(was 0.77) and in a liquidity drought 0.88 (was 0.89); adaptive coverage stays at 0.90 and 0.89.

## 4. How to evaluate it yourself (about 10 minutes)

1. `make run`: read the pass bars at the end of the output, then open `reports/report.html`.
   Check: the calibration curve hugs the diagonal; stale bonds have wider ranges but similar coverage.
2. `make run SEED=777`: a market nobody has seen. Coverage at 90% should land roughly in 0.87–0.94.
3. `make benchmark`: compare with the tables above.
4. `make stress`: in `reports/stress/stress_sector_crash.svg` static coverage dips after the crash;
   the adaptive line recovers within days.
5. `make test`: all tests pass.
6. Try to break it (see `docs/TESTING.md`): delete a column, add a 1000-rupee print, add a callable bond,
   give it a 60-bond market.

## 5. Known limitations (say these before an interviewer finds them)
* Results are on simulated data; the simulator encodes my assumptions about the market.
* Ranges target traded prices (including print noise), so they over-cover the noise-free true value
  (0.945 at the 90% level).
* Regime-switch world: static 90% coverage 0.85 and worst group 0.81 miss pass bars (2 of 40 checks); adaptive coverage 0.90.
* Small positive bias (≈ +0.3 to +0.6 bp after the online correction): the model still under-reacts to persistent trends.
* After a sector crash static coverage falls to 0.73 for the rest of the window; adaptive conformal restores 0.90 within about a week.
* Holidays are weekends only; callable, floating and amortising bonds are out of scope.
