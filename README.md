# Illiquid Bond Valuation with Calibrated Confidence Ranges

**Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

Prices Indian corporate bonds that rarely trade. For every bond and day it returns a point estimate
(credit spread, clean price) **plus 50/80/90/95/99% ranges with a distribution-free coverage
guarantee**, and proves the ranges are honest on data the model has never seen.

## Run it (one command)

```bash
make run
```

Only Docker (and `make`) is needed; Python and all libraries are installed inside the image at pinned versions.
Without `make`, the same thing in plain Docker:

```bash
docker build -t bondval . && docker run --rm -v "$PWD/reports:/app/reports" bondval
```

Either way it builds the Docker image and runs the end-to-end evaluation on the committed sample market
(`data/sample`, seed 2026). It finishes in about 10 s after the build; the cold build plus run is
timed in CI and must stay under 180 s. Outputs land in `reports/`.

| Command | What it does |
|---|---|
| `make run` | build + fit + evaluate + value every bond + write reports |
| `make run SEED=999` | same, on a **brand-new simulated market** generated with that seed |
| `make run DATA=/path/to/folder` | same, on **your own market data** (format below) |
| `make test` | full test suite inside the container (89 tests; property tests generate 60–150 cases each) |
| `make stress` | four shock scenarios, static vs adaptive conformal |
| `make full` | 5 unseen seeds + 3 "sealed" market types (summary in `reports/full/`) |
| `make benchmark` | our design vs 6 alternative algorithms on 6 unseen worlds (`reports/benchmark/`) |
| `make local-run`, `make local-test` | the same without Docker (uses `uv` and the same lockfile) |

Value a single bond and see why:

```bash
uv run bondval value --data data/sample --isin INE08100001
```

## Headline results (sample market, test window, never used for development)

| | Model | Strongest baseline (last trade + market move) |
|---|---|---|
| Spread error, MAE | **10.0 bp** | 15.5 bp |
| 90% range coverage (target 0.90) | **0.909** | 0.894 |
| 90% range width | **44.6 bp** | 61.8 bp |
| 99% range coverage (target 0.99) | **0.991** | 0.991 |
| Spread error vs hidden true value | **8.5 bp** (price 0.28 per ₹100) | 15.4 bp |

Improvement vs the best baseline: 5.0–5.9 bp (95% day-block bootstrap), Diebold-Mariano p = 2e-81.
Bad-print screen vs hidden labels: 15/15 injected bad prints caught, 1 false alarm in 10,053 clean prints.
Across 5 more unseen seeds: MAE 9.4–10.2 bp vs 14.1–14.7 bp, 90% coverage 0.91–0.92; all 40 pass bars met
across the 8 extra worlds (tightest: wide-spread world, worst liquidity group 0.854 vs the 0.85 bar).
All pre-registered pass bars are in `config/evaluation.toml`; results per world in `reports/full/full_summary.md`.
Numbers above are from x86 (Intel/AMD), where they are identical on every machine tested. On ARM64 (e.g. Apple
Silicon, CI runner) the math libraries round last digits differently: MAE 10.06 bp, 90% coverage 0.904, all pass bars met.

**Against alternative algorithms** (mean of 6 unseen worlds, `make benchmark`): the anchor-plus-correction design
beats anchor-only (15.9 bp) and LightGBM without an anchor (18.9 bp) everywhere. With the state-space features
a *linear* correction is now as good as LightGBM (10.3 vs 10.4 bp; linear significantly better in 1 of 6
worlds), reported as found rather than hidden. Among 7 range methods, all normalised ones are within 2% on
interval score (CQR best, 57.8 vs 58.9); ours keeps the worst liquidity group highest in the hardest world
(0.87; CQR 0.82), vs 0.76 for constant-width ranges. What every metric means and how to check it: [`docs/EVALUATION.md`](docs/EVALUATION.md).

![calibration](reports/calibration.svg)
![baselines](reports/baseline_error.svg)
![width](reports/baseline_width.svg)
![stress](reports/stress/stress_sector_crash.svg)

## How it works

```mermaid
flowchart LR
    A[CSV inputs<br/>bonds, trades,<br/>G-sec curve, ratings] --> B[Validate<br/>reject rows with reasons]
    B --> C[Pricing core<br/>SEBI Act/Act, XIRR yield,<br/>NSS G-sec curve]
    C --> D[Market state<br/>bad-print screen,<br/>spread matrix, daily indices]
    D --> E[Point-in-time features<br/>anchor = last trade + move,<br/>issuer, segment,<br/>state-space filters]
    E --> F[LightGBM<br/>residual model + scale model]
    F --> G[Conformal layer<br/>Mondrian, asymmetric,<br/>adaptive under shift]
    G --> H[Spread range -> price range<br/>valuations.csv, report.html]
```

1. **Prices from spreads.** Every trade is turned into a credit spread over a Nelson-Siegel-Svensson
   G-sec curve fitted each day. Modelling spreads isolates credit from rates: a +150 bp rate shock
   leaves coverage unchanged.
2. **Anchor, then learn the correction.** The anchor is the bond's last traded spread plus the market
   move since (rating-bucket and sector indices), else the issuer's latest trade, else the segment level.
   LightGBM learns the *residual*, so it handles spread levels it never saw (trees cannot extrapolate).
3. **Online bias correction.** Each day the estimate is nudged by half the exponentially weighted mean error
   of prints on *strictly earlier* days (half-life 10 days), like a desk re-marking after seeing the tape.
   A per-bond Kalman filter on the bond's offset from its segment adds "how stale and how noisy is this
   bond's own history" as features. A joint state-space filter (rating-bucket factor + issuer premium +
   bond basis) shares information across bonds: a print in one bond moves its silent siblings. Its
   filtered value and uncertainty are two more features.
4. **Difficulty model.** A second LightGBM, trained on a later disjoint window, predicts the size of the
   error. It is multiplied by a volatility factor from recent standardised errors (strictly earlier days),
   so ranges widen within days of a shock. Score = error / predicted difficulty.
5. **Conformal ranges.** Split-conformal quantiles of that score, per liquidity group, separately for each
   tail, with the finite-sample correction; tails with few scores are shrunk toward the symmetric quantile.
   All levels come from one distribution, so ranges are nested. In streaming use, adaptive conformal
   inference re-tunes the levels after every observed trade (`*_adaptive` columns in `valuations.csv`).
6. **Spread range → price range.** Price falls monotonically in spread, so coverage carries over exactly.

Details and reasoning: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Input format

A directory with four CSV files. Column names are case-insensitive and common alternatives are accepted
(`price`, `Trade Date`, `coupon_rate`, ...). Real-world formats load as-is (a test rewrites the sample
market this way and checks it loads identically):

* dates `2024-03-31`, `31-03-2024`, `31/03/2024` or `31-Mar-2024` (day/month order inferred; if every
  date is ambiguous, Indian day-first is assumed and reported)
* coupons and yields as `0.0825`, `8.25` or `8.25%`; numbers with thousands separators (`1,01,250.50`)
* frequency `2` or `Semi-Annual`; tenors `5`, `6M`, `10Y`; ratings `CRISIL AA+ (Stable)`, `[ICRA]AA`, `IND A-`
* comma, semicolon, tab or pipe separated; UTF-8 or Excel (cp1252) encoding
* prices per ₹100 of face, or per bond if `face_value` is given (e.g. 1,01,250 on a ₹1 lakh face)

| File | Required columns | Optional |
|---|---|---|
| `bonds.csv` | isin, issuer_id, sector, coupon, frequency, issue_date, maturity_date | issue_size_cr, instrument_type, callable, rating, face_value |
| `trades.csv` | isin, trade_date, clean_price, size_cr | trade_id |
| `gov_curve.csv` | date, tenor_years, yield | |
| `ratings.csv` | date, issuer_id, rating | (optional if `bonds.csv` has `rating`) |

Bad rows are rejected with a reason (`reports/rejected_rows.csv`), never crash the run. A missing file or
required column exits with code 2 and a one-line message. A `truth/` sub-folder (simulation only) enables
the comparison against hidden true values.

Out of scope, rejected with a reason: callable, floating-rate and amortising bonds.

Small markets degrade gracefully: with too little history to train LightGBM safely, the engine falls back
to the rule-based anchor (`model mode: anchor_only` in the output) and the conformal ranges stay calibrated,
just wider. With too little history to calibrate at all, it exits with code 2 and says how much is missing.

## Outputs (`reports/`)

`valuations.csv` (every live bond: spread, clean price, DV01, 50–99% spread and price ranges, the same ranges
after adaptive re-tuning (`*_adaptive`), flags such as
`no_own_trades`, `stale`, `near_maturity`), `metrics.json`, `report.html` (self-contained), SVG charts,
`rejected_rows.csv`, `stress/`, `full/`.

## Testing

`make test` runs 89 tests (property-based ones generate 60–150 cases each): SEBI convention cases worked by hand, QuantLib parity (golden fixtures
plus a live check), property-based tests (price falls as yield rises, ranges nest), a bit-exact
no-look-ahead test, a manipulation test, metamorphic tests, coverage across seeds, a MAPIE cross-check,
input-validation cases and the submission checks. How to check it yourself: [`docs/TESTING.md`](docs/TESTING.md).

## Layout

```
src/bondval/    valuation engine (never imports the simulator; enforced by a test)
src/simulator/  synthetic Indian corporate bond market with hidden true values
tests/          unit, property, oracle, statistical, invariant, end-to-end
config/         pre-registered evaluation protocol and pass bars
data/sample/    committed sample market (seed 2026)
reports/        generated results
docs/           decisions, testing guide, plan, AI audit log
```

Dependencies are pinned exactly (`pyproject.toml`, `uv.lock`, nothing newer than 2026-11-20); Docker base
images are pinned by digest. The runtime image needs only numpy, pandas, scipy and LightGBM.
