# Benchmark: our design vs alternatives

Mean over 6 worlds never used in development (seed 2026 sample, seeds 101-103, regime-switch and fat-tail worlds). Same splits, same calibration window, same test window for every method.

## Point estimate (spread, bp; lower is better)

`worlds_ours_better_p05` = worlds where ours has lower error with Diebold-Mariano p < 0.05.

| method | mae_bps | rmse_bps | bias_bps | stale_mae | worlds_ours_better_p05 |
|---|---|---|---|---|---|
| anchor_only | 15.86 | 20.19 | 0.22 | 17.25 | 6 |
| ridge_residual | 10.31 | 13.43 | 0.35 | 11.48 | 0 |
| lgbm_direct_level | 18.89 | 32.33 | -3.2 | 21.37 | 6 |
| lgbm_residual_A | 10.44 | 13.58 | 0.47 | 11.61 | 1 |
| ours_no_online | 10.43 | 13.57 | 0.21 | 11.63 | 2 |
| ours | 10.41 | 13.54 | 0.11 | 11.58 | - |

## Confidence ranges (all around the same point estimate)

Targets: cov80 = 0.80, cov90 = 0.90, cov95 = 0.95. `worst_group_cov90` = lowest coverage across liquidity groups (mean over worlds; `_min` = worst world). `iscore` = Winkler interval score (lower is better).

| method | cov90 | worst_group_cov90 | group_gap90 | width90 | iscore90 | cov80 | cov95 | iscore80 | iscore95 | width_err_spearman | worst_group_cov90_min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | 0.906 | 0.843 | 0.112 | 43.88 | 58.73 | 0.82 | 0.949 | 48.045 | 70.215 | -0.012 | 0.757 |
| gaussian_hetero | 0.915 | 0.893 | 0.042 | 47.246 | 58.73 | 0.829 | 0.953 | 48.336 | 69.143 | 0.127 | 0.864 |
| conformal_abs | 0.898 | 0.834 | 0.115 | 42.482 | 58.728 | 0.793 | 0.948 | 47.983 | 70.071 | 0.024 | 0.757 |
| conformal_norm | 0.902 | 0.881 | 0.043 | 45.163 | 58.408 | 0.8 | 0.955 | 47.883 | 69.557 | 0.127 | 0.852 |
| cqr | 0.895 | 0.878 | 0.04 | 42.506 | 57.763 | 0.794 | 0.944 | 47.379 | 68.758 | 0.147 | 0.819 |
| mondrian_norm_sym | 0.902 | 0.871 | 0.059 | 45.779 | 58.658 | 0.804 | 0.961 | 47.975 | 70.589 | 0.12 | 0.852 |
| ours | 0.907 | 0.88 | 0.054 | 46.433 | 58.922 | 0.807 | 0.962 | 48.102 | 71.289 | 0.12 | 0.867 |

## Per world

| world | seed | method | mae_bps | bias_bps |
|---|---|---|---|---|
| standard | 2026 | anchor_only | 15.45 | -0.28 |
| standard | 2026 | ridge_residual | 9.78 | 0.04 |
| standard | 2026 | lgbm_direct_level | 17.67 | -7.58 |
| standard | 2026 | lgbm_residual_A | 10.1 | 0.72 |
| standard | 2026 | ours_no_online | 10.04 | 0.44 |
| standard | 2026 | ours | 10.03 | 0.2 |
| standard | 101 | anchor_only | 15.13 | 0.39 |
| standard | 101 | ridge_residual | 9.64 | 1.06 |
| standard | 101 | lgbm_direct_level | 18.91 | 9.27 |
| standard | 101 | lgbm_residual_A | 9.8 | 0.6 |
| standard | 101 | ours_no_online | 9.75 | 0.25 |
| standard | 101 | ours | 9.78 | 0.04 |
| standard | 102 | anchor_only | 15.81 | 0.1 |
| standard | 102 | ridge_residual | 10.09 | 0.4 |
| standard | 102 | lgbm_direct_level | 18.84 | -2.66 |
| standard | 102 | lgbm_residual_A | 10.27 | 0.61 |
| standard | 102 | ours_no_online | 10.18 | 0.57 |
| standard | 102 | ours | 10.17 | 0.42 |
| standard | 103 | anchor_only | 14.44 | 0.49 |
| standard | 103 | ridge_residual | 9.3 | 0.12 |
| standard | 103 | lgbm_direct_level | 17.27 | -5.62 |
| standard | 103 | lgbm_residual_A | 9.39 | 1.12 |
| standard | 103 | ours_no_online | 9.43 | 0.1 |
| standard | 103 | ours | 9.43 | 0.25 |
| regime_switch | 201 | anchor_only | 17.96 | 0.11 |
| regime_switch | 201 | ridge_residual | 12.72 | 2.83 |
| regime_switch | 201 | lgbm_direct_level | 21.44 | -0.89 |
| regime_switch | 201 | lgbm_residual_A | 12.78 | 1.43 |
| regime_switch | 201 | ours_no_online | 12.8 | 1.87 |
| regime_switch | 201 | ours | 12.75 | 0.84 |
| fat_tails | 201 | anchor_only | 16.37 | 0.53 |
| fat_tails | 201 | ridge_residual | 10.31 | -2.32 |
| fat_tails | 201 | lgbm_direct_level | 19.24 | -11.7 |
| fat_tails | 201 | lgbm_residual_A | 10.31 | -1.65 |
| fat_tails | 201 | ours_no_online | 10.38 | -1.99 |
| fat_tails | 201 | ours | 10.31 | -1.09 |

| world | seed | method | cov90 | worst_group_cov90 | width90 | iscore90 |
|---|---|---|---|---|---|---|
| standard | 2026 | gaussian | 0.91 | 0.845 | 42.235 | 53.549 |
| standard | 2026 | gaussian_hetero | 0.912 | 0.905 | 44.425 | 54.823 |
| standard | 2026 | conformal_abs | 0.9 | 0.834 | 40.556 | 53.46 |
| standard | 2026 | conformal_norm | 0.907 | 0.9 | 43.527 | 54.624 |
| standard | 2026 | cqr | 0.894 | 0.887 | 40.627 | 53.372 |
| standard | 2026 | mondrian_norm_sym | 0.906 | 0.873 | 44.168 | 54.895 |
| standard | 2026 | ours | 0.909 | 0.884 | 44.603 | 55.468 |
| standard | 101 | gaussian | 0.91 | 0.86 | 42.542 | 53.353 |
| standard | 101 | gaussian_hetero | 0.925 | 0.913 | 47.437 | 55.603 |
| standard | 101 | conformal_abs | 0.908 | 0.856 | 41.834 | 53.292 |
| standard | 101 | conformal_norm | 0.92 | 0.908 | 46.385 | 55.225 |
| standard | 101 | cqr | 0.891 | 0.859 | 40.169 | 52.931 |
| standard | 101 | mondrian_norm_sym | 0.914 | 0.9 | 45.757 | 55.112 |
| standard | 101 | ours | 0.916 | 0.9 | 46.452 | 55.489 |
| standard | 102 | gaussian | 0.915 | 0.873 | 42.907 | 53.558 |
| standard | 102 | gaussian_hetero | 0.921 | 0.906 | 46.152 | 55.994 |
| standard | 102 | conformal_abs | 0.906 | 0.861 | 41.584 | 53.424 |
| standard | 102 | conformal_norm | 0.906 | 0.886 | 44.263 | 55.439 |
| standard | 102 | cqr | 0.919 | 0.909 | 43.209 | 53.155 |
| standard | 102 | mondrian_norm_sym | 0.91 | 0.869 | 45.095 | 56.05 |
| standard | 102 | ours | 0.919 | 0.882 | 46.346 | 56.499 |
| standard | 103 | gaussian | 0.92 | 0.864 | 42.49 | 52.415 |
| standard | 103 | gaussian_hetero | 0.908 | 0.88 | 41.059 | 51.721 |
| standard | 103 | conformal_abs | 0.921 | 0.864 | 42.679 | 52.454 |
| standard | 103 | conformal_norm | 0.911 | 0.88 | 41.819 | 51.863 |
| standard | 103 | cqr | 0.933 | 0.913 | 42.853 | 50.786 |
| standard | 103 | mondrian_norm_sym | 0.911 | 0.87 | 43.102 | 52.668 |
| standard | 103 | ours | 0.909 | 0.871 | 42.689 | 52.492 |
| regime_switch | 201 | gaussian | 0.857 | 0.757 | 46.172 | 78.236 |
| regime_switch | 201 | gaussian_hetero | 0.905 | 0.864 | 55.293 | 71.99 |
| regime_switch | 201 | conformal_abs | 0.849 | 0.757 | 44.72 | 78.907 |
| regime_switch | 201 | conformal_norm | 0.89 | 0.852 | 52.881 | 71.909 |
| regime_switch | 201 | cqr | 0.836 | 0.819 | 44.356 | 76.197 |
| regime_switch | 201 | mondrian_norm_sym | 0.888 | 0.852 | 53.001 | 71.85 |
| regime_switch | 201 | ours | 0.9 | 0.877 | 54.691 | 72.273 |
| fat_tails | 201 | gaussian | 0.922 | 0.857 | 46.935 | 61.267 |
| fat_tails | 201 | gaussian_hetero | 0.917 | 0.89 | 49.11 | 62.252 |
| fat_tails | 201 | conformal_abs | 0.902 | 0.833 | 43.52 | 60.833 |
| fat_tails | 201 | conformal_norm | 0.88 | 0.861 | 42.104 | 61.386 |
| fat_tails | 201 | cqr | 0.897 | 0.881 | 43.823 | 60.136 |
| fat_tails | 201 | mondrian_norm_sym | 0.884 | 0.861 | 43.552 | 61.375 |
| fat_tails | 201 | ours | 0.886 | 0.867 | 43.817 | 61.311 |
