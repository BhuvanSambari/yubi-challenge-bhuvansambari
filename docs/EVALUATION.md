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
| Invariants | 57 automated tests (no look-ahead, nesting, determinism, metamorphic shift, QuantLib parity…) |
| Speed | batch bonds/second, single-bond p50/p99 latency, end-to-end time, cold build + run time |

## 3. Benchmark against alternative algorithms (`make benchmark`)

Mean over 6 unseen worlds. Every method uses the same splits; range methods share the same point estimate,
so only the range method differs. Full tables: `reports/benchmark/benchmark.md`.

**Point estimate**

| Method | MAE | Stale-bond MAE | Ours significantly better in |
|---|---|---|---|
| Rule-based anchor only (strong desk baseline) | 15.9 | 17.3 | 6 / 6 worlds |
| LightGBM on spread level, no anchor | 19.3 | 21.9 | 6 / 6 |
| Linear (ridge) correction of the anchor | 12.1 | 13.7 | 2 / 6 |
| Ours without the A+B refit | 11.9 | 13.7 | 1 / 6 |
| **Ours** | **11.8** | **13.6** | – |

Reading: the anchor is the key design choice (dropping it costs 7.5 bp; trees cannot extrapolate levels).
The learned correction adds ~4 bp over the anchor. Most of that gain is already captured by a linear
correction; LightGBM's extra gain is small but consistent (best in every world on average, significant in 2/6).

**Confidence ranges (90%)**

| Method | Coverage | Worst group (mean / worst world) | Width | Interval score |
|---|---|---|---|---|
| Gaussian, constant width | 0.900 | 0.800 / **0.650** | 49.3 | 66.8 |
| Gaussian with difficulty model | 0.901 | 0.870 / 0.716 | 51.7 | 67.2 |
| Split conformal, absolute residual | 0.896 | 0.790 / **0.650** | 48.4 | 67.0 |
| Normalised conformal | 0.897 | 0.865 / 0.724 | 50.9 | 67.0 |
| CQR (Romano et al. 2019) | 0.894 | 0.867 / 0.794 | 49.3 | **66.0** |
| Ours, symmetric tails (ablation) | 0.900 | 0.860 / 0.724 | 52.1 | 67.6 |
| **Ours** (normalised, Mondrian, asymmetric) | 0.894 | **0.873 / 0.802** | 51.4 | 67.4 |

Reading, honestly:
* Every calibrated method hits ~0.90 on average; the **difference is in the worst case**. Constant-width
  methods give stale bonds only 65% coverage in the hardest world. Ours has the best worst-group coverage
  (never below 0.80 in any world).
* On interval score all methods are within ~2%; CQR is slightly better on unseen worlds (ours was best on
  the development world: 66.0 vs 67.2). I did **not** switch methods after seeing test results, because
  that is tuning on the test set. CQR (or a CQR + Mondrian hybrid) is the first thing I would try next,
  validated on fresh worlds.
* At 95% our asymmetric tails are noisier (each tail uses half the scores): interval score 81.1 vs 78.4 for CQR.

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
* Seed 105 worst group 0.84 and regime-switch static coverage 0.83 miss pass bars (3 of 40 checks).
* Small positive bias (≈ +0.6 to +1.5 bp): the model under-reacts to persistent trends.
* Holidays are weekends only; callable, floating and amortising bonds are out of scope.
