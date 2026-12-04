# Build plan (as executed)

| Phase | Deliverable | Exit check |
|---|---|---|
| 0 | Repo skeleton, pinned deps, Dockerfile, Makefile | `make run` builds |
| 1 | Simulator with hidden fair values, shocks, sealed worlds | manifest + truth files written |
| 2 | Pricing core (SEBI conventions, XIRR, NSS curve) | QuantLib golden parity 1e-9 |
| 3 | Input contract and validation | every bad-row type rejected with a reason |
| 4 | Market state, point-in-time features, baselines | bit-exact no-look-ahead test |
| 5 | LightGBM point + scale models, conformal, ACI | coverage on 40 exchangeable seeds |
| 6 | Evaluation: metrics, bootstrap, Diebold-Mariano, stress, full run | pre-registered pass bars |
| 7 | README, SUBMISSION, decisions, testing guide, AI audit log | doc tests pass |
| 8 | Docker cold build + run timing, CI | < 180 s, same numbers as local |

Rules followed: development on seed 42 only; reported numbers on untouched seeds; pass bars written before
the first evaluation; code freeze after submission.
