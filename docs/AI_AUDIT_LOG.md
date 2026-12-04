# AI assistance audit log

Tools: Claude Code (Claude Opus 5.5) wrote most code under review; every item below was caught by
running the code or the tests, not by reading it.

| # | What the AI produced | How it was caught | Diagnosis and fix |
|---|---|---|---|
| 1 | `ql.CashFlows.duration(leg, rate, Modified, False, settle, settle)` in the golden-fixture script | Script crashed: no such overload | QuantLib's InterestRate overload takes a single settlement date. Removed the extra argument. |
| 2 | One global column-alias table for all input files (`date` listed as an alias of `trade_date`) | Loading the simulated market failed: `ratings.csv` lost its `date` column | Aliases leaked across files. Aliases are now applied only to columns that belong to that file; a test loads every file with alternative headers. |
