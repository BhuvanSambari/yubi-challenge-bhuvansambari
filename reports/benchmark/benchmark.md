# Benchmark: our design vs alternatives

Mean over 6 worlds never used in development (seed 2026 sample, seeds 101-103, regime-switch and fat-tail worlds). Same splits, same calibration window, same test window for every method.

## Point estimate (spread, bp; lower is better)

`worlds_ours_better_p05` = worlds where ours has lower error with Diebold-Mariano p < 0.05.

| method | mae_bps | rmse_bps | bias_bps | stale_mae | worlds_ours_better_p05 |
|---|---|---|---|---|---|
| anchor_only | 15.86 | 20.19 | 0.22 | 17.25 | 6 |
| ridge_residual | 10.31 | 13.43 | 0.35 | 11.48 | 0 |
| lgbm_direct_level | 18.9 | 32.33 | -3.2 | 21.39 | 6 |
| lgbm_residual_A | 10.43 | 13.57 | 0.46 | 11.6 | 1 |
| ours_no_online | 10.42 | 13.56 | 0.22 | 11.62 | 1 |
| ours | 10.4 | 13.54 | 0.11 | 11.58 | - |

## Confidence ranges (all around the same point estimate)

Targets: cov80 = 0.80, cov90 = 0.90, cov95 = 0.95. `worst_group_cov90` = lowest coverage across liquidity groups (mean over worlds; `_min` = worst world). `iscore` = Winkler interval score (lower is better).

| method | cov90 | worst_group_cov90 | group_gap90 | width90 | iscore90 | cov80 | cov95 | iscore80 | iscore95 | width_err_spearman | worst_group_cov90_min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | 0.906 | 0.849 | 0.108 | 43.918 | 58.699 | 0.821 | 0.949 | 48.031 | 70.139 | -0.003 | 0.761 |
| gaussian_hetero | 0.915 | 0.895 | 0.042 | 47.523 | 58.848 | 0.831 | 0.953 | 48.412 | 69.238 | 0.127 | 0.88 |
| conformal_abs | 0.894 | 0.828 | 0.12 | 42.043 | 58.698 | 0.789 | 0.947 | 47.943 | 70.234 | -0.032 | 0.749 |
| conformal_norm | 0.903 | 0.885 | 0.039 | 45.481 | 58.454 | 0.803 | 0.958 | 47.945 | 69.642 | 0.127 | 0.857 |
| cqr | 0.893 | 0.877 | 0.039 | 42.209 | 57.665 | 0.793 | 0.947 | 47.379 | 68.801 | 0.144 | 0.815 |
| mondrian_norm_sym | 0.907 | 0.886 | 0.045 | 46.346 | 58.734 | 0.805 | 0.959 | 48.008 | 70.7 | 0.119 | 0.864 |
| ours | 0.911 | 0.891 | 0.048 | 47.042 | 58.991 | 0.808 | 0.96 | 48.126 | 71.346 | 0.119 | 0.867 |

## Per world

| world | seed | method | mae_bps | bias_bps |
|---|---|---|---|---|
| standard | 2026 | anchor_only | 15.45 | -0.28 |
| standard | 2026 | ridge_residual | 9.78 | 0.04 |
| standard | 2026 | lgbm_direct_level | 17.67 | -7.61 |
| standard | 2026 | lgbm_residual_A | 10.08 | 0.81 |
| standard | 2026 | ours_no_online | 10.02 | 0.41 |
| standard | 2026 | ours | 10.01 | 0.18 |
| standard | 101 | anchor_only | 15.13 | 0.39 |
| standard | 101 | ridge_residual | 9.64 | 1.06 |
| standard | 101 | lgbm_direct_level | 18.91 | 9.4 |
| standard | 101 | lgbm_residual_A | 9.8 | 0.6 |
| standard | 101 | ours_no_online | 9.77 | 0.36 |
| standard | 101 | ours | 9.79 | 0.09 |
| standard | 102 | anchor_only | 15.81 | 0.1 |
| standard | 102 | ridge_residual | 10.09 | 0.4 |
| standard | 102 | lgbm_direct_level | 18.86 | -2.62 |
| standard | 102 | lgbm_residual_A | 10.23 | 0.6 |
| standard | 102 | ours_no_online | 10.17 | 0.6 |
| standard | 102 | ours | 10.15 | 0.43 |
| standard | 103 | anchor_only | 14.44 | 0.49 |
| standard | 103 | ridge_residual | 9.3 | 0.12 |
| standard | 103 | lgbm_direct_level | 17.31 | -5.68 |
| standard | 103 | lgbm_residual_A | 9.42 | 1.11 |
| standard | 103 | ours_no_online | 9.4 | 0.14 |
| standard | 103 | ours | 9.4 | 0.27 |
| regime_switch | 201 | anchor_only | 17.96 | 0.11 |
| regime_switch | 201 | ridge_residual | 12.72 | 2.83 |
| regime_switch | 201 | lgbm_direct_level | 21.32 | -0.85 |
| regime_switch | 201 | lgbm_residual_A | 12.73 | 1.37 |
| regime_switch | 201 | ours_no_online | 12.79 | 1.76 |
| regime_switch | 201 | ours | 12.74 | 0.79 |
| fat_tails | 201 | anchor_only | 16.37 | 0.53 |
| fat_tails | 201 | ridge_residual | 10.31 | -2.32 |
| fat_tails | 201 | lgbm_direct_level | 19.34 | -11.83 |
| fat_tails | 201 | lgbm_residual_A | 10.34 | -1.72 |
| fat_tails | 201 | ours_no_online | 10.38 | -1.95 |
| fat_tails | 201 | ours | 10.32 | -1.07 |

| world | seed | method | cov90 | worst_group_cov90 | width90 | iscore90 |
|---|---|---|---|---|---|---|
| standard | 2026 | gaussian | 0.913 | 0.864 | 42.345 | 53.57 |
| standard | 2026 | gaussian_hetero | 0.913 | 0.903 | 44.409 | 54.345 |
| standard | 2026 | conformal_abs | 0.887 | 0.811 | 39.344 | 53.53 |
| standard | 2026 | conformal_norm | 0.908 | 0.903 | 43.579 | 54.171 |
| standard | 2026 | cqr | 0.891 | 0.883 | 40.036 | 53.575 |
| standard | 2026 | mondrian_norm_sym | 0.912 | 0.9 | 44.216 | 54.304 |
| standard | 2026 | ours | 0.912 | 0.897 | 44.227 | 54.555 |
| standard | 101 | gaussian | 0.913 | 0.864 | 42.326 | 53.257 |
| standard | 101 | gaussian_hetero | 0.922 | 0.909 | 47.888 | 56.08 |
| standard | 101 | conformal_abs | 0.904 | 0.847 | 41.341 | 53.17 |
| standard | 101 | conformal_norm | 0.914 | 0.903 | 46.429 | 55.575 |
| standard | 101 | cqr | 0.898 | 0.876 | 40.633 | 52.492 |
| standard | 101 | mondrian_norm_sym | 0.919 | 0.902 | 47.172 | 55.866 |
| standard | 101 | ours | 0.923 | 0.908 | 47.776 | 56.167 |
| standard | 102 | gaussian | 0.914 | 0.878 | 42.985 | 53.637 |
| standard | 102 | gaussian_hetero | 0.917 | 0.897 | 46.218 | 56.247 |
| standard | 102 | conformal_abs | 0.902 | 0.865 | 41.226 | 53.501 |
| standard | 102 | conformal_norm | 0.904 | 0.885 | 44.038 | 55.704 |
| standard | 102 | cqr | 0.914 | 0.902 | 42.439 | 52.828 |
| standard | 102 | mondrian_norm_sym | 0.907 | 0.878 | 45.003 | 56.375 |
| standard | 102 | ours | 0.913 | 0.88 | 46.112 | 56.692 |
| standard | 103 | gaussian | 0.92 | 0.868 | 42.452 | 52.339 |
| standard | 103 | gaussian_hetero | 0.905 | 0.88 | 41.14 | 51.52 |
| standard | 103 | conformal_abs | 0.916 | 0.868 | 41.799 | 52.217 |
| standard | 103 | conformal_norm | 0.911 | 0.888 | 42.077 | 51.684 |
| standard | 103 | cqr | 0.93 | 0.905 | 42.459 | 50.736 |
| standard | 103 | mondrian_norm_sym | 0.918 | 0.893 | 43.219 | 52.18 |
| standard | 103 | ours | 0.919 | 0.89 | 43.521 | 52.38 |
| regime_switch | 201 | gaussian | 0.858 | 0.761 | 46.409 | 78.1 |
| regime_switch | 201 | gaussian_hetero | 0.909 | 0.881 | 55.612 | 72.19 |
| regime_switch | 201 | conformal_abs | 0.85 | 0.749 | 44.729 | 78.87 |
| regime_switch | 201 | conformal_norm | 0.905 | 0.877 | 54.473 | 72.027 |
| regime_switch | 201 | cqr | 0.834 | 0.815 | 44.024 | 76.34 |
| regime_switch | 201 | mondrian_norm_sym | 0.9 | 0.877 | 54.332 | 71.982 |
| regime_switch | 201 | ours | 0.904 | 0.901 | 55.568 | 72.476 |
| fat_tails | 201 | gaussian | 0.921 | 0.857 | 46.988 | 61.292 |
| fat_tails | 201 | gaussian_hetero | 0.922 | 0.902 | 49.873 | 62.704 |
| fat_tails | 201 | conformal_abs | 0.902 | 0.829 | 43.816 | 60.9 |
| fat_tails | 201 | conformal_norm | 0.877 | 0.857 | 42.29 | 61.562 |
| fat_tails | 201 | cqr | 0.895 | 0.881 | 43.66 | 60.019 |
| fat_tails | 201 | mondrian_norm_sym | 0.889 | 0.864 | 44.137 | 61.698 |
| fat_tails | 201 | ours | 0.895 | 0.867 | 45.045 | 61.675 |
