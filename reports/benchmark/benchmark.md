# Benchmark: our design vs alternatives

Mean over 6 worlds never used in development (seed 2026 sample, seeds 101-103, regime-switch and fat-tail worlds). Same splits, same calibration window, same test window for every method.

## Point estimate (spread, bp; lower is better)

`worlds_ours_better_p05` = worlds where ours has lower error with Diebold-Mariano p < 0.05.

| method | mae_bps | rmse_bps | bias_bps | stale_mae | worlds_ours_better_p05 |
|---|---|---|---|---|---|
| anchor_only | 15.86 | 20.19 | 0.22 | 17.25 | 6 |
| ridge_residual | 11.58 | 15.08 | 0.6 | 13.25 | 1 |
| lgbm_direct_level | 19.41 | 32.99 | -3.17 | 21.99 | 6 |
| lgbm_residual_A | 11.68 | 15.23 | 1.36 | 13.51 | 4 |
| ours_no_online | 11.56 | 15.05 | 0.6 | 13.37 | 3 |
| ours | 11.46 | 14.92 | 0.31 | 13.18 | - |

## Confidence ranges (all around the same point estimate)

Targets: cov80 = 0.80, cov90 = 0.90, cov95 = 0.95. `worst_group_cov90` = lowest coverage across liquidity groups (mean over worlds; `_min` = worst world). `iscore` = Winkler interval score (lower is better).

| method | cov90 | worst_group_cov90 | group_gap90 | width90 | iscore90 | cov80 | cov95 | iscore80 | iscore95 | width_err_spearman | worst_group_cov90_min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | 0.904 | 0.793 | 0.17 | 48.371 | 64.867 | 0.817 | 0.946 | 53.181 | 77.007 | -0.001 | 0.667 |
| gaussian_hetero | 0.905 | 0.882 | 0.048 | 50.45 | 64.903 | 0.823 | 0.945 | 53.148 | 76.599 | 0.17 | 0.782 |
| conformal_abs | 0.899 | 0.786 | 0.172 | 47.59 | 64.963 | 0.789 | 0.953 | 53.108 | 76.753 | 0.007 | 0.663 |
| conformal_norm | 0.899 | 0.876 | 0.048 | 49.449 | 64.485 | 0.795 | 0.951 | 52.792 | 76.824 | 0.17 | 0.794 |
| cqr | 0.896 | 0.867 | 0.053 | 48.15 | 64.282 | 0.788 | 0.951 | 53.007 | 76.03 | 0.187 | 0.807 |
| mondrian_norm_sym | 0.902 | 0.872 | 0.062 | 50.456 | 65.057 | 0.797 | 0.949 | 52.943 | 78.028 | 0.159 | 0.794 |
| ours | 0.903 | 0.879 | 0.055 | 50.744 | 64.975 | 0.796 | 0.949 | 53.071 | 78.23 | 0.16 | 0.811 |

## Per world

| world | seed | method | mae_bps | bias_bps |
|---|---|---|---|---|
| standard | 2026 | anchor_only | 15.45 | -0.28 |
| standard | 2026 | ridge_residual | 11.0 | 1.25 |
| standard | 2026 | lgbm_direct_level | 18.1 | -7.44 |
| standard | 2026 | lgbm_residual_A | 11.55 | 1.95 |
| standard | 2026 | ours_no_online | 11.31 | 1.25 |
| standard | 2026 | ours | 11.28 | 0.63 |
| standard | 101 | anchor_only | 15.13 | 0.39 |
| standard | 101 | ridge_residual | 10.56 | 2.26 |
| standard | 101 | lgbm_direct_level | 19.25 | 9.56 |
| standard | 101 | lgbm_residual_A | 10.94 | 2.58 |
| standard | 101 | ours_no_online | 10.74 | 1.1 |
| standard | 101 | ours | 10.73 | 0.35 |
| standard | 102 | anchor_only | 15.81 | 0.1 |
| standard | 102 | ridge_residual | 11.29 | -0.22 |
| standard | 102 | lgbm_direct_level | 19.33 | -3.0 |
| standard | 102 | lgbm_residual_A | 11.25 | 0.6 |
| standard | 102 | ours_no_online | 11.2 | 0.66 |
| standard | 102 | ours | 11.15 | 0.48 |
| standard | 103 | anchor_only | 14.44 | 0.49 |
| standard | 103 | ridge_residual | 10.53 | -0.98 |
| standard | 103 | lgbm_direct_level | 17.84 | -5.91 |
| standard | 103 | lgbm_residual_A | 10.6 | 1.81 |
| standard | 103 | ours_no_online | 10.5 | -0.46 |
| standard | 103 | ours | 10.44 | 0.16 |
| regime_switch | 201 | anchor_only | 17.96 | 0.11 |
| regime_switch | 201 | ridge_residual | 14.6 | 5.57 |
| regime_switch | 201 | lgbm_direct_level | 22.18 | -0.09 |
| regime_switch | 201 | lgbm_residual_A | 14.16 | 3.63 |
| regime_switch | 201 | ours_no_online | 14.07 | 3.84 |
| regime_switch | 201 | ours | 13.8 | 1.67 |
| fat_tails | 201 | anchor_only | 16.37 | 0.53 |
| fat_tails | 201 | ridge_residual | 11.52 | -4.28 |
| fat_tails | 201 | lgbm_direct_level | 19.75 | -12.14 |
| fat_tails | 201 | lgbm_residual_A | 11.55 | -2.39 |
| fat_tails | 201 | ours_no_online | 11.52 | -2.77 |
| fat_tails | 201 | ours | 11.36 | -1.41 |

| world | seed | method | cov90 | worst_group_cov90 | width90 | iscore90 |
|---|---|---|---|---|---|---|
| standard | 2026 | gaussian | 0.903 | 0.785 | 45.616 | 60.614 |
| standard | 2026 | gaussian_hetero | 0.904 | 0.889 | 48.34 | 60.559 |
| standard | 2026 | conformal_abs | 0.892 | 0.77 | 44.217 | 60.635 |
| standard | 2026 | conformal_norm | 0.893 | 0.875 | 46.814 | 60.377 |
| standard | 2026 | cqr | 0.886 | 0.842 | 44.15 | 60.16 |
| standard | 2026 | mondrian_norm_sym | 0.901 | 0.897 | 48.044 | 60.26 |
| standard | 2026 | ours | 0.903 | 0.9 | 47.954 | 60.131 |
| standard | 101 | gaussian | 0.908 | 0.805 | 46.468 | 59.144 |
| standard | 101 | gaussian_hetero | 0.903 | 0.886 | 47.618 | 59.158 |
| standard | 101 | conformal_abs | 0.904 | 0.801 | 45.846 | 59.109 |
| standard | 101 | conformal_norm | 0.905 | 0.886 | 47.931 | 59.212 |
| standard | 101 | cqr | 0.896 | 0.843 | 45.317 | 59.019 |
| standard | 101 | mondrian_norm_sym | 0.903 | 0.882 | 46.484 | 59.068 |
| standard | 101 | ours | 0.907 | 0.893 | 47.474 | 59.095 |
| standard | 102 | gaussian | 0.916 | 0.8 | 48.263 | 59.79 |
| standard | 102 | gaussian_hetero | 0.933 | 0.925 | 53.76 | 62.322 |
| standard | 102 | conformal_abs | 0.919 | 0.808 | 48.705 | 59.866 |
| standard | 102 | conformal_norm | 0.924 | 0.918 | 52.105 | 61.613 |
| standard | 102 | cqr | 0.917 | 0.903 | 50.138 | 60.121 |
| standard | 102 | mondrian_norm_sym | 0.927 | 0.878 | 53.457 | 62.681 |
| standard | 102 | ours | 0.926 | 0.906 | 53.582 | 62.914 |
| standard | 103 | gaussian | 0.922 | 0.855 | 47.6 | 58.2 |
| standard | 103 | gaussian_hetero | 0.924 | 0.901 | 49.864 | 58.383 |
| standard | 103 | conformal_abs | 0.928 | 0.864 | 49.359 | 58.648 |
| standard | 103 | conformal_norm | 0.924 | 0.901 | 49.835 | 58.373 |
| standard | 103 | cqr | 0.922 | 0.897 | 47.47 | 57.023 |
| standard | 103 | mondrian_norm_sym | 0.924 | 0.89 | 51.481 | 59.44 |
| standard | 103 | ours | 0.925 | 0.888 | 52.323 | 60.013 |
| regime_switch | 201 | gaussian | 0.854 | 0.667 | 51.223 | 84.898 |
| regime_switch | 201 | gaussian_hetero | 0.844 | 0.782 | 50.622 | 82.663 |
| regime_switch | 201 | conformal_abs | 0.849 | 0.663 | 50.199 | 85.39 |
| regime_switch | 201 | conformal_norm | 0.852 | 0.794 | 52.314 | 81.915 |
| regime_switch | 201 | cqr | 0.835 | 0.807 | 49.945 | 83.272 |
| regime_switch | 201 | mondrian_norm_sym | 0.851 | 0.794 | 52.142 | 81.99 |
| regime_switch | 201 | ours | 0.853 | 0.811 | 51.93 | 81.115 |
| fat_tails | 201 | gaussian | 0.921 | 0.845 | 51.059 | 66.556 |
| fat_tails | 201 | gaussian_hetero | 0.922 | 0.91 | 52.496 | 66.332 |
| fat_tails | 201 | conformal_abs | 0.901 | 0.809 | 47.214 | 66.128 |
| fat_tails | 201 | conformal_norm | 0.896 | 0.882 | 47.696 | 65.419 |
| fat_tails | 201 | cqr | 0.919 | 0.912 | 51.882 | 66.097 |
| fat_tails | 201 | mondrian_norm_sym | 0.904 | 0.891 | 51.126 | 66.901 |
| fat_tails | 201 | ours | 0.905 | 0.876 | 51.199 | 66.584 |
