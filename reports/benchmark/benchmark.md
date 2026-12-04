# Benchmark: our design vs alternatives

Mean over 6 worlds never used in development (seed 2026 sample, seeds 101-103, regime-switch and fat-tail worlds). Same splits, same calibration window, same test window for every method.

## Point estimate (spread, bp; lower is better)

`worlds_ours_better_p05` = worlds where ours has lower error with Diebold-Mariano p < 0.05.

| method | mae_bps | rmse_bps | bias_bps | stale_mae | worlds_ours_better_p05 |
|---|---|---|---|---|---|
| anchor_only | 15.86 | 20.19 | 0.22 | 17.25 | 6 |
| ridge_residual | 12.05 | 15.68 | 0.57 | 13.66 | 2 |
| lgbm_direct_level | 19.32 | 32.6 | -3.03 | 21.85 | 6 |
| lgbm_residual_A | 11.94 | 15.52 | 1.31 | 13.7 | 1 |
| ours | 11.84 | 15.38 | 0.57 | 13.56 | - |

## Confidence ranges (all around the same point estimate)

Targets: cov80 = 0.80, cov90 = 0.90, cov95 = 0.95. `worst_group_cov90` = lowest coverage across liquidity groups (mean over worlds; `_min` = worst world). `iscore` = Winkler interval score (lower is better).

| method | cov90 | worst_group_cov90 | group_gap90 | width90 | iscore90 | cov80 | cov95 | iscore80 | iscore95 | width_err_spearman | worst_group_cov90_min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | 0.9 | 0.8 | 0.16 | 49.29 | 66.846 | 0.813 | 0.943 | 54.84 | 79.283 | -0.038 | 0.65 |
| gaussian_hetero | 0.901 | 0.87 | 0.053 | 51.667 | 67.235 | 0.817 | 0.941 | 55.114 | 79.503 | 0.153 | 0.716 |
| conformal_abs | 0.896 | 0.79 | 0.165 | 48.394 | 66.957 | 0.789 | 0.955 | 54.79 | 79.052 | -0.015 | 0.65 |
| conformal_norm | 0.897 | 0.865 | 0.054 | 50.947 | 66.99 | 0.804 | 0.949 | 54.884 | 79.071 | 0.153 | 0.724 |
| cqr | 0.894 | 0.867 | 0.055 | 49.273 | 66.004 | 0.793 | 0.948 | 54.336 | 78.36 | 0.181 | 0.794 |
| mondrian_norm_sym | 0.9 | 0.86 | 0.077 | 52.099 | 67.625 | 0.804 | 0.945 | 55.068 | 80.356 | 0.152 | 0.724 |
| ours | 0.894 | 0.873 | 0.058 | 51.403 | 67.383 | 0.798 | 0.947 | 55.056 | 81.053 | 0.154 | 0.802 |

## Per world

| world | seed | method | mae_bps | bias_bps |
|---|---|---|---|---|
| standard | 2026 | anchor_only | 15.45 | -0.28 |
| standard | 2026 | ridge_residual | 11.62 | 1.83 |
| standard | 2026 | lgbm_direct_level | 18.02 | -7.04 |
| standard | 2026 | lgbm_residual_A | 11.87 | 2.57 |
| standard | 2026 | ours | 11.64 | 1.47 |
| standard | 101 | anchor_only | 15.13 | 0.39 |
| standard | 101 | ridge_residual | 11.05 | 1.6 |
| standard | 101 | lgbm_direct_level | 19.08 | 9.28 |
| standard | 101 | lgbm_residual_A | 11.18 | 1.4 |
| standard | 101 | ours | 11.08 | 0.4 |
| standard | 102 | anchor_only | 15.81 | 0.1 |
| standard | 102 | ridge_residual | 11.77 | -0.37 |
| standard | 102 | lgbm_direct_level | 19.27 | -2.73 |
| standard | 102 | lgbm_residual_A | 11.53 | 0.43 |
| standard | 102 | ours | 11.5 | 0.64 |
| standard | 103 | anchor_only | 14.44 | 0.49 |
| standard | 103 | ridge_residual | 11.16 | -1.12 |
| standard | 103 | lgbm_direct_level | 17.76 | -5.68 |
| standard | 103 | lgbm_residual_A | 10.97 | 1.62 |
| standard | 103 | ours | 10.87 | -0.49 |
| regime_switch | 201 | anchor_only | 17.96 | 0.11 |
| regime_switch | 201 | ridge_residual | 14.85 | 5.29 |
| regime_switch | 201 | lgbm_direct_level | 22.1 | -0.06 |
| regime_switch | 201 | lgbm_residual_A | 14.37 | 3.98 |
| regime_switch | 201 | ours | 14.28 | 3.96 |
| fat_tails | 201 | anchor_only | 16.37 | 0.53 |
| fat_tails | 201 | ridge_residual | 11.82 | -3.82 |
| fat_tails | 201 | lgbm_direct_level | 19.7 | -11.95 |
| fat_tails | 201 | lgbm_residual_A | 11.7 | -2.17 |
| fat_tails | 201 | ours | 11.7 | -2.59 |

| world | seed | method | cov90 | worst_group_cov90 | width90 | iscore90 |
|---|---|---|---|---|---|---|
| standard | 2026 | gaussian | 0.897 | 0.792 | 46.957 | 63.054 |
| standard | 2026 | gaussian_hetero | 0.908 | 0.894 | 50.3 | 63.073 |
| standard | 2026 | conformal_abs | 0.871 | 0.751 | 43.266 | 63.657 |
| standard | 2026 | conformal_norm | 0.894 | 0.877 | 48.107 | 62.787 |
| standard | 2026 | cqr | 0.893 | 0.875 | 47.24 | 62.48 |
| standard | 2026 | mondrian_norm_sym | 0.901 | 0.876 | 49.565 | 63.157 |
| standard | 2026 | ours | 0.896 | 0.876 | 49.498 | 62.687 |
| standard | 101 | gaussian | 0.913 | 0.831 | 47.88 | 61.047 |
| standard | 101 | gaussian_hetero | 0.906 | 0.895 | 48.965 | 61.594 |
| standard | 101 | conformal_abs | 0.909 | 0.826 | 47.095 | 60.956 |
| standard | 101 | conformal_norm | 0.902 | 0.893 | 48.432 | 61.512 |
| standard | 101 | cqr | 0.903 | 0.852 | 47.726 | 61.122 |
| standard | 101 | mondrian_norm_sym | 0.906 | 0.885 | 49.198 | 61.874 |
| standard | 101 | ours | 0.901 | 0.874 | 49.811 | 62.611 |
| standard | 102 | gaussian | 0.911 | 0.833 | 49.666 | 61.288 |
| standard | 102 | gaussian_hetero | 0.931 | 0.916 | 55.307 | 63.476 |
| standard | 102 | conformal_abs | 0.919 | 0.837 | 50.508 | 61.399 |
| standard | 102 | conformal_norm | 0.921 | 0.903 | 53.717 | 62.84 |
| standard | 102 | cqr | 0.9 | 0.874 | 49.765 | 61.687 |
| standard | 102 | mondrian_norm_sym | 0.933 | 0.906 | 56.543 | 64.513 |
| standard | 102 | ours | 0.93 | 0.906 | 56.511 | 65.598 |
| standard | 103 | gaussian | 0.915 | 0.839 | 47.814 | 60.456 |
| standard | 103 | gaussian_hetero | 0.92 | 0.909 | 50.616 | 60.497 |
| standard | 103 | conformal_abs | 0.92 | 0.839 | 48.533 | 60.578 |
| standard | 103 | conformal_norm | 0.927 | 0.909 | 51.813 | 60.9 |
| standard | 103 | cqr | 0.915 | 0.904 | 48.595 | 59.665 |
| standard | 103 | mondrian_norm_sym | 0.922 | 0.892 | 51.874 | 61.312 |
| standard | 103 | ours | 0.907 | 0.901 | 50.65 | 61.758 |
| regime_switch | 201 | gaussian | 0.85 | 0.65 | 51.879 | 88.23 |
| regime_switch | 201 | gaussian_hetero | 0.83 | 0.716 | 50.844 | 86.903 |
| regime_switch | 201 | conformal_abs | 0.85 | 0.65 | 51.592 | 88.374 |
| regime_switch | 201 | conformal_norm | 0.836 | 0.724 | 51.676 | 86.396 |
| regime_switch | 201 | cqr | 0.841 | 0.794 | 50.815 | 84.459 |
| regime_switch | 201 | mondrian_norm_sym | 0.834 | 0.724 | 51.623 | 86.491 |
| regime_switch | 201 | ours | 0.832 | 0.802 | 49.666 | 83.977 |
| fat_tails | 201 | gaussian | 0.916 | 0.857 | 51.547 | 67.001 |
| fat_tails | 201 | gaussian_hetero | 0.911 | 0.889 | 53.972 | 67.864 |
| fat_tails | 201 | conformal_abs | 0.905 | 0.837 | 49.368 | 66.778 |
| fat_tails | 201 | conformal_norm | 0.902 | 0.882 | 51.941 | 67.504 |
| fat_tails | 201 | cqr | 0.912 | 0.901 | 51.496 | 66.611 |
| fat_tails | 201 | mondrian_norm_sym | 0.907 | 0.878 | 53.791 | 68.403 |
| fat_tails | 201 | ours | 0.897 | 0.881 | 52.28 | 67.669 |
