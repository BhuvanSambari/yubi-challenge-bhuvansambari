# How to test it yourself

1. **Fresh clone, one command.** Clone into an empty folder, then run `time make run`. It must finish under
   3 minutes including the build. Open `reports/report.html`.
2. **All tests.** Run `make test` (inside Docker) or `make local-test`.
3. **Check one price by hand.** Take an annual-coupon bond from `reports/valuations.csv`. In Google Sheets
   use `=PRICE(settlement, maturity, coupon, yield, 100, 1, 1)`, where yield = G-sec curve yield at the bond's
   maturity + `spread_bps`/10000. It should match `clean_price` to a few decimals. Pick a period without a
   29 February: SEBI's leap-year rule and Sheets' Actual/Actual differ only there.
4. **A market the model has never seen.** Run `make run SEED=999`. Coverage should stay near the targets.
5. **Try to break it.**
   * Delete the `size_cr` column from `data/sample/trades.csv` → one-line error, exit code 2.
   * Add a trade with price `1000` → it shows up as `rejected_implausible`, not in the valuation.
   * Add a callable bond → listed in `reports/rejected_rows.csv` with the reason.
   (Restore the file with `git checkout data/sample` afterwards.)
6. **Stress.** Run `make stress` and open `reports/stress/stress_sector_crash.svg`. The grey line (static)
   dips after the shock; the orange line (adaptive) recovers. You should be able to explain why.
7. **Generalisation.** Run `make full` and read `reports/full/full_summary.md`.
8. **Against other algorithms.** Run `make benchmark` and compare with `docs/EVALUATION.md`.

## What the automated suite covers

| Layer | Tests |
|---|---|
| Conventions | SEBI leap-year rule, stub periods, business-day rules (expected values worked by hand) |
| Oracle parity | 80 QuantLib golden cases (dirty price, duration, yield) + live QuantLib check |
| Properties (Hypothesis) | yield↔price round trip; price positive, falling and convex in yield; ranges nested |
| Curve | NSS fit within 0.5 bp; latest-curve lookup never looks ahead |
| Input contract | aliases and % units; messy real-world formats (DD-MM-YYYY, `;`/tab, cp1252, `Semi-Annual`, `10Y`, agency-prefixed ratings, per-bond prices) load identically; each bad-row type rejected with its reason; clear fatal errors; `value` refuses unknown ISINs, bad, pre-data and post-maturity dates with exit 2 |
| Conformal | order statistics; coverage on exchangeable data over 40 seeds; pooling; ACI after a shift; MAPIE match |
| Invariants | no look-ahead (bit-exact); manipulation-resistant; deterministic; input-order invariant; +50 bp metamorphic shift; ordered and finite outputs; engine never imports simulator |
| Improvements | online bias uses only strictly earlier days and matches a hand-computed EWMA; Kalman parameters use training prints only; filter uncertainty grows with staleness; shrunk tails nested and finite; adaptive ranges nested |
| Benchmark | all 6 point estimators and 7 range methods run; ours beats the anchor; conformal methods calibrated and nested in width |
| End-to-end | CLI output contract; 1-day and 1-week markets give a clean input error; coverage on 3 unseen seeds; repository layout; SUBMISSION.md ≤ 800 words |
