# Benchmark: our design vs alternatives

Mean over 6 worlds never used in development (seed 2026 sample, seeds 101-103, regime-switch and fat-tail worlds). Same splits, same calibration window, same test window for every method.

## Point estimate (spread, bp; lower is better)

`worlds_ours_better_p05` = worlds where ours has lower error with Diebold-Mariano p < 0.05.

| method | mae_bps | rmse_bps | bias_bps | stale_mae | worlds_ours_better_p05 |
|---|---|---|---|---|---|
| anchor_only | 15.86 | 20.19 | 0.22 | 17.25 | 6 |
| ridge_residual | 10.31 | 13.43 | 0.35 | 11.48 | 0 |
| lgbm_direct_level | 18.9 | 32.34 | -3.18 | 21.39 | 6 |
| lgbm_residual_A | 10.44 | 13.58 | 0.47 | 11.62 | 1 |
| ours_no_online | 10.43 | 13.57 | 0.22 | 11.63 | 1 |
| ours | 10.41 | 13.54 | 0.12 | 11.59 | - |

## Confidence ranges (all around the same point estimate)

Targets: cov80 = 0.80, cov90 = 0.90, cov95 = 0.95. `worst_group_cov90` = lowest coverage across liquidity groups (mean over worlds; `_min` = worst world). `iscore` = Winkler interval score (lower is better).

| method | cov90 | worst_group_cov90 | group_gap90 | width90 | iscore90 | cov80 | cov95 | iscore80 | iscore95 | width_err_spearman | worst_group_cov90_min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | 0.908 | 0.844 | 0.112 | 43.869 | 58.709 | 0.82 | 0.948 | 48.028 | 70.188 | 0.016 | 0.753 |
| gaussian_hetero | 0.914 | 0.898 | 0.04 | 47.381 | 58.826 | 0.831 | 0.953 | 48.401 | 69.246 | 0.126 | 0.88 |
| conformal_abs | 0.895 | 0.827 | 0.122 | 42.207 | 58.655 | 0.791 | 0.947 | 47.976 | 70.3 | 0.01 | 0.749 |
| conformal_norm | 0.906 | 0.89 | 0.037 | 45.791 | 58.555 | 0.804 | 0.954 | 47.951 | 69.408 | 0.126 | 0.87 |
| cqr | 0.893 | 0.876 | 0.037 | 42.052 | 57.817 | 0.794 | 0.945 | 47.466 | 68.8 | 0.144 | 0.815 |
| mondrian_norm_sym | 0.905 | 0.884 | 0.045 | 46.094 | 58.724 | 0.806 | 0.957 | 48.023 | 70.306 | 0.122 | 0.87 |
| ours | 0.909 | 0.887 | 0.048 | 46.724 | 58.921 | 0.81 | 0.959 | 48.161 | 70.997 | 0.121 | 0.87 |

## Per world

| world | seed | method | mae_bps | bias_bps |
|---|---|---|---|---|
| standard | 2026 | anchor_only | 15.45 | -0.28 |
| standard | 2026 | ridge_residual | 9.78 | 0.04 |
| standard | 2026 | lgbm_direct_level | 17.68 | -7.59 |
| standard | 2026 | lgbm_residual_A | 10.1 | 0.79 |
| standard | 2026 | ours_no_online | 10.03 | 0.34 |
| standard | 2026 | ours | 10.02 | 0.15 |
| standard | 101 | anchor_only | 15.13 | 0.39 |
| standard | 101 | ridge_residual | 9.64 | 1.06 |
| standard | 101 | lgbm_direct_level | 18.92 | 9.42 |
| standard | 101 | lgbm_residual_A | 9.84 | 0.52 |
| standard | 101 | ours_no_online | 9.75 | 0.36 |
| standard | 101 | ours | 9.77 | 0.1 |
| standard | 102 | anchor_only | 15.81 | 0.1 |
| standard | 102 | ridge_residual | 10.09 | 0.4 |
| standard | 102 | lgbm_direct_level | 18.78 | -2.58 |
| standard | 102 | lgbm_residual_A | 10.23 | 0.67 |
| standard | 102 | ours_no_online | 10.17 | 0.63 |
| standard | 102 | ours | 10.16 | 0.45 |
| standard | 103 | anchor_only | 14.44 | 0.49 |
| standard | 103 | ridge_residual | 9.3 | 0.12 |
| standard | 103 | lgbm_direct_level | 17.31 | -5.67 |
| standard | 103 | lgbm_residual_A | 9.4 | 1.09 |
| standard | 103 | ours_no_online | 9.43 | 0.14 |
| standard | 103 | ours | 9.43 | 0.27 |
| regime_switch | 201 | anchor_only | 17.96 | 0.11 |
| regime_switch | 201 | ridge_residual | 12.72 | 2.83 |
| regime_switch | 201 | lgbm_direct_level | 21.38 | -0.88 |
| regime_switch | 201 | lgbm_residual_A | 12.78 | 1.39 |
| regime_switch | 201 | ours_no_online | 12.79 | 1.84 |
| regime_switch | 201 | ours | 12.74 | 0.83 |
| fat_tails | 201 | anchor_only | 16.37 | 0.53 |
| fat_tails | 201 | ridge_residual | 10.31 | -2.32 |
| fat_tails | 201 | lgbm_direct_level | 19.35 | -11.77 |
| fat_tails | 201 | lgbm_residual_A | 10.28 | -1.6 |
| fat_tails | 201 | ours_no_online | 10.4 | -1.97 |
| fat_tails | 201 | ours | 10.33 | -1.09 |

| world | seed | method | cov90 | worst_group_cov90 | width90 | iscore90 |
|---|---|---|---|---|---|---|
| standard | 2026 | gaussian | 0.915 | 0.86 | 42.366 | 53.6 |
| standard | 2026 | gaussian_hetero | 0.91 | 0.904 | 44.453 | 54.718 |
| standard | 2026 | conformal_abs | 0.899 | 0.834 | 40.17 | 53.447 |
| standard | 2026 | conformal_norm | 0.911 | 0.906 | 44.566 | 54.744 |
| standard | 2026 | cqr | 0.899 | 0.892 | 40.713 | 53.603 |
| standard | 2026 | mondrian_norm_sym | 0.914 | 0.907 | 45.071 | 54.874 |
| standard | 2026 | ours | 0.913 | 0.895 | 45.127 | 55.232 |
| standard | 101 | gaussian | 0.913 | 0.86 | 42.37 | 53.134 |
| standard | 101 | gaussian_hetero | 0.929 | 0.921 | 47.114 | 55.374 |
| standard | 101 | conformal_abs | 0.9 | 0.839 | 41.118 | 53.051 |
| standard | 101 | conformal_norm | 0.922 | 0.913 | 46.358 | 55.085 |
| standard | 101 | cqr | 0.89 | 0.863 | 39.458 | 52.938 |
| standard | 101 | mondrian_norm_sym | 0.918 | 0.893 | 46.115 | 55.207 |
| standard | 101 | ours | 0.923 | 0.899 | 46.709 | 55.429 |
| standard | 102 | gaussian | 0.913 | 0.873 | 42.851 | 53.588 |
| standard | 102 | gaussian_hetero | 0.915 | 0.901 | 46.119 | 56.323 |
| standard | 102 | conformal_abs | 0.899 | 0.857 | 40.881 | 53.455 |
| standard | 102 | conformal_norm | 0.903 | 0.889 | 44.043 | 55.805 |
| standard | 102 | cqr | 0.916 | 0.906 | 42.739 | 53.069 |
| standard | 102 | mondrian_norm_sym | 0.908 | 0.883 | 44.73 | 56.063 |
| standard | 102 | ours | 0.913 | 0.89 | 45.515 | 56.168 |
| standard | 103 | gaussian | 0.921 | 0.864 | 42.316 | 52.38 |
| standard | 103 | gaussian_hetero | 0.908 | 0.88 | 41.387 | 51.759 |
| standard | 103 | conformal_abs | 0.921 | 0.864 | 42.354 | 52.388 |
| standard | 103 | conformal_norm | 0.911 | 0.88 | 41.616 | 51.802 |
| standard | 103 | cqr | 0.934 | 0.901 | 42.873 | 50.747 |
| standard | 103 | mondrian_norm_sym | 0.913 | 0.873 | 43.162 | 52.576 |
| standard | 103 | ours | 0.914 | 0.875 | 43.448 | 52.686 |
| regime_switch | 201 | gaussian | 0.86 | 0.753 | 46.317 | 78.096 |
| regime_switch | 201 | gaussian_hetero | 0.907 | 0.881 | 55.383 | 72.21 |
| regime_switch | 201 | conformal_abs | 0.853 | 0.749 | 45.284 | 78.557 |
| regime_switch | 201 | conformal_norm | 0.905 | 0.881 | 55.079 | 72.171 |
| regime_switch | 201 | cqr | 0.827 | 0.815 | 43.182 | 76.316 |
| regime_switch | 201 | mondrian_norm_sym | 0.894 | 0.881 | 53.188 | 71.847 |
| regime_switch | 201 | ours | 0.9 | 0.892 | 54.615 | 72.183 |
| fat_tails | 201 | gaussian | 0.924 | 0.853 | 46.996 | 61.456 |
| fat_tails | 201 | gaussian_hetero | 0.918 | 0.899 | 49.832 | 62.573 |
| fat_tails | 201 | conformal_abs | 0.9 | 0.817 | 43.433 | 61.032 |
| fat_tails | 201 | conformal_norm | 0.882 | 0.87 | 43.083 | 61.723 |
| fat_tails | 201 | cqr | 0.893 | 0.882 | 43.345 | 60.228 |
| fat_tails | 201 | mondrian_norm_sym | 0.885 | 0.87 | 44.301 | 61.778 |
| fat_tails | 201 | ours | 0.889 | 0.87 | 44.93 | 61.829 |
