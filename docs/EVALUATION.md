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
| Invariants | 89 automated tests (no look-ahead, nesting, determinism, metamorphic shift, QuantLib parity…) |
| Speed | batch bonds/second, single-bond p50/p99 latency, end-to-end time, cold build + run time |

## 3. Benchmark against alternative algorithms (`make benchmark`)

Mean over 6 unseen worlds. Every method uses the same splits; range methods share the same point estimate,
so only the range method differs. Full tables: `reports/benchmark/benchmark.md`.

**Point estimate**

| Method | MAE | Stale-bond MAE | Ours significantly better in |
|---|---|---|---|
| Rule-based anchor only (strong desk baseline) | 15.9 | 17.3 | 6 / 6 worlds |
| LightGBM on spread level, no anchor | 18.9 | 21.4 | 6 / 6 |
| Linear (ridge) correction of the anchor | **10.3** | **11.5** | 0 / 6 (ridge significantly better in 1 / 6) |
| Ours without the A+B refit | 10.4 | 11.6 | 1 / 6 |
| Ours without the online bias correction | 10.4 | 11.6 | 2 / 6 |
| **Ours** (LightGBM correction) | 10.4 | 11.6 | – |

Reading: the anchor is the key design choice (dropping it costs 8.5 bp; trees cannot extrapolate levels).
The learned correction adds ~5.5 bp over the anchor. Since the joint state-space features were added (D13),
a linear correction captures all of it: ridge is 0.1 bp lower on average and significantly better in the
sample world. I report this rather than switch after seeing these worlds; a ridge or blended correction,
chosen on development worlds and checked on fresh sealed ones, is the first next step. The online bias
correction still halves the residual bias (+0.21 → +0.11 bp).

**Confidence ranges (90%)**

| Method | Coverage | Worst group (mean / worst world) | Width | Interval score |
|---|---|---|---|---|
| Gaussian, constant width | 0.906 | 0.843 / **0.757** | 43.9 | 58.7 |
| Gaussian with difficulty model | 0.915 | 0.893 / 0.864 | 47.2 | 58.7 |
| Split conformal, absolute residual | 0.898 | 0.834 / **0.757** | 42.5 | 58.7 |
| Normalised conformal | 0.902 | 0.881 / 0.852 | 45.2 | 58.4 |
| CQR (Romano et al. 2019) | 0.895 | 0.878 / 0.819 | 42.5 | **57.8** |
| Ours, symmetric tails (ablation) | 0.902 | 0.871 / 0.852 | 45.8 | 58.7 |
| **Ours** (normalised, Mondrian, asymmetric, shrunk tails) | 0.907 | 0.880 / **0.867** | 46.4 | 58.9 |

Reading, honestly:
* Every calibrated method hits ~0.90 on average; the **difference is in the worst case**. Constant-width
  methods give stale bonds only 76% coverage in the hardest world; normalised methods stay at 0.82–0.87,
  ours highest. The difficulty model (shared by all normalised methods) does most of the work; our
  Mondrian asymmetric layer adds little over plain normalised conformal.
* On interval score all methods are within 2%; CQR is best but has the weakest worst-world group (0.819).
* At 95% the asymmetric tails are noisier (each tail uses half the scores): interval score 71.3 vs 68.8 for
  CQR.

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

## 3c. Third-round improvements: joint state-space features + volatility-scaled ranges

Chosen on development worlds only; acceptance rules fixed beforehand (lower MAE in ≥ 9/12 worlds and
significant in most; coverage in [0.87, 0.94]; worst group not lower by > 0.01; interval score not worse;
crash coverage not lower by > 0.02). A first attempt without volatility scaling failed the last rule on
seeds 801–812 (by 0.0001) and was not merged. The final version was then run once on 12 fresh worlds
(seeds 901–910, a sector crash, a regime switch):

| Sealed worlds (mean of 12) | Previous (D12) | Current (D13) |
|---|---|---|
| Spread MAE | 12.30 | **11.09** (better in 12 / 12, Diebold-Mariano p < 0.05 in 12) |
| 90% coverage / worst group | 0.889 / 0.857 | **0.908 / 0.878** |
| 90% width | 50.9 | **49.2** |
| Interval score 90% | 73.8 | **67.2** |
| Sector-crash world: coverage / worst group | 0.79 / 0.64 | **0.89 / 0.83** |

Stress scenarios (`make stress`, static 90% coverage): sector crash 0.76 → **0.85**, liquidity drought
0.88 → **0.91**, rate shock 0.90 → 0.92, downgrade wave 0.90 → 0.92; adaptive coverage stays at 0.90.
Cost: about 2 s more per run; in one world the worst liquidity group fell from 0.86 to 0.83 (lower in 4 of 12).
Details: `docs/DECISIONS.md`, D13.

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
  (0.97 at the 90% level).
* Wide-spread world: worst liquidity group 0.854, just above the 0.85 bar; all 40 pass-bar checks in the 8 extra worlds pass.
* Residual bias after the online correction is small but not zero: +0.0 to +0.4 bp in standard worlds, +0.8 in the regime-switch world, −1.1 with fat tails (persistent trends are under-tracked).
* After a sector crash static coverage falls to 0.85 for the rest of the window (worst 5 days 0.57); adaptive conformal restores 0.90 within about a week.
* Holidays are weekends only; callable, floating and amortising bonds are out of scope.
