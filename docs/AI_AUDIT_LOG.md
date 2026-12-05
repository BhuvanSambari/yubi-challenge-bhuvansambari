# AI assistance audit log

Tools: Claude Code (Claude Opus 5.5) wrote most code under review; every item below was caught by
running the code or the tests, not by reading it.

| # | What the AI produced | How it was caught | Diagnosis and fix |
|---|---|---|---|
| 1 | `ql.CashFlows.duration(leg, rate, Modified, False, settle, settle)` in the golden-fixture script | Script crashed: no such overload | QuantLib's InterestRate overload takes a single settlement date. Removed the extra argument. |
| 2 | One global column-alias table for all input files (`date` listed as an alias of `trade_date`) | Loading the simulated market failed: `ratings.csv` lost its `date` column | Aliases leaked across files. Aliases are now applied only to columns that belong to that file; a test loads every file with alternative headers. |
| 3 | Vectorised Newton solver that kept iterating until *every* row converged | The no-look-ahead test failed: rewriting future trades moved past valuations by ~1e-11 bp | Converged rows kept taking tiny extra steps, so a row's result depended on which other rows were in the batch. Rows are now frozen once converged; past valuations are bit-identical after any future rewrite. |
| 4 | `df.to_markdown(...) if hasattr(df, "to_markdown") else ...` to write the summary table | `bondval full` crashed at the very end with `ImportError: tabulate` | `hasattr` is always true; the method exists but needs an optional package. Replaced with a 6-line markdown writer, no new dependency. |
| 5 | Kalman filter whose noise level was normalised by the median spread over **all** prints | The bit-exact no-look-ahead test failed: rewriting future trades changed past features | The median included future prints, a subtle look-ahead. It now uses training-window prints only, and a new test checks the filter parameters ignore any change after the training window. |
| 6 | Date parser `pd.to_datetime(..., dayfirst=False)`, and rating/frequency parsers that accepted only the simulator's own spellings | My pre-submission audit: rewriting the sample market in common Indian formats (`02-01-2024`, `CRISIL AA+ (Stable)`, `Semi-Annual`, `;` separators) silently misread 2 January as 1 February and treated ratings as unrated | Day/month order is now inferred from the data (a field > 12 settles it; otherwise day-first, reported); ratings, frequencies, tenors, separators, encodings and per-bond prices are normalised; a metamorphic test checks the messy copy loads identically. |
