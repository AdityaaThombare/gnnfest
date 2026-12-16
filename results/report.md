

## Selected-window feature build and rule evaluation

- Window: 2022-09-03 through 2022-09-10 inclusive (3,207,867 rows).
- Final 6-hour rolling community snapshots: 31; per split: `{'train': 20, 'val': 5, 'test': 6}`.
- G5 prefix check passed: `True`. Weekday is cached only as `sensitivity_g1_day_of_week` and excluded from main feature groups.
- Feature cache: `<CACHE_DIR>/pict_aml_hi_small_sep03_sep10_features.parquet` (Parquet, Zstandard).
- Total load, feature build and cache time: 2594.49s; peak RSS: 5967 MiB.

| Stage | Seconds | Peak RSS MiB | Increase MiB |
|---|---:|---:|---:|
| load_filter_split | 76.53 | 2548 | 2352 |
| rules_final_params_full_window | 303.53 | 4304 | 2618 |
| rolling_communities_6h | 2043.99 | 3040 | 139 |
| g5_prefix_leakage_check | 0.06 | 2265 | 19 |
| G1_G2_and_weekday_sensitivity | 100.99 | 5678 | 3416 |
| G6_propagation | 61.74 | 5967 | 2750 |
| assemble_feature_groups | 0.30 | 4008 | 965 |
| write_parquet_cache | 6.19 | 5034 | 105 |

Final test-split rule metrics were calculated once after validation-only parameter selection; see `results/rules_metrics_test.csv`.


## Selected-window feature build and rule evaluation

- Window: 2022-09-03 through 2022-09-10 inclusive (3,207,867 rows).
- Final 6-hour rolling community snapshots: 31; per split: `{'train': 20, 'val': 5, 'test': 6}`.
- G5 prefix check passed: `True`. Weekday is cached only as `sensitivity_g1_day_of_week` and excluded from main feature groups.
- Feature cache: `<CACHE_DIR>/pict_aml_hi_small_sep03_sep10_features.parquet` (Parquet, Zstandard).
- Total load, feature build and cache time: 8885.51s; peak RSS: 5481 MiB.

| Stage | Seconds | Peak RSS MiB | Increase MiB |
|---|---:|---:|---:|
| load_filter_split | 15.91 | 2547 | 2351 |
| rules_final_params_full_window | 63.75 | 4208 | 2522 |
| rolling_communities_6h | 1319.22 | 3301 | 398 |
| g5_prefix_leakage_check | 0.07 | 2478 | 18 |
| G1_G2_and_weekday_sensitivity | 7363.71 | 4603 | 2129 |
| G6_propagation | 79.69 | 5481 | 3495 |
| assemble_feature_groups | 2.04 | 3748 | 1133 |
| write_parquet_cache | 36.72 | 4747 | 90 |

Final test-split rule metrics were calculated once after validation-only parameter selection; see `results/rules_metrics_test.csv`.


## Selected-window feature build and rule evaluation

- Window: 2022-09-03 through 2022-09-10 inclusive (3,207,867 rows).
- Final 6-hour rolling community snapshots: 31; per split: `{'train': 19, 'val': 5, 'test': 6}`.
- G5 prefix check passed: `True`. Weekday is cached only as `sensitivity_g1_day_of_week` and excluded from main feature groups.
- Feature cache: `<CACHE_DIR>/pict_aml_hi_small_sep03_sep10_features.parquet` (Parquet, Zstandard).
- Total load, feature build and cache time: 9920.27s; peak RSS: 5188 MiB.

| Stage | Seconds | Peak RSS MiB | Increase MiB |
|---|---:|---:|---:|
| load_filter_split | 16.67 | 2548 | 2352 |
| rules_final_params_full_window | 7306.99 | 3892 | 2207 |
| rolling_communities_6h | 1842.28 | 2622 | 482 |
| g5_prefix_leakage_check | 0.34 | 2438 | 19 |
| G1_G2_and_weekday_sensitivity | 539.19 | 5188 | 2757 |
| G6_propagation | 206.46 | 4941 | 2591 |
| assemble_feature_groups | 0.68 | 3053 | 1536 |
| write_parquet_cache | 6.37 | 4113 | 109 |

Final test-split rule metrics were calculated once after validation-only parameter selection; see `results/rules_metrics_test.csv`.


## Selected-window feature build and rule evaluation

- Window: 2022-09-03 through 2022-09-10 inclusive (3,207,867 rows).
- Final 6-hour rolling community snapshots: 31; per split: `{'train': 19, 'val': 5, 'test': 6}`.
- G5 prefix check passed: `True`. Weekday is cached only as `sensitivity_g1_day_of_week` and excluded from main feature groups.
- Feature cache: `<CACHE_DIR>/pict_aml_hi_small_sep03_sep10_features.parquet` (Parquet, Zstandard).
- Total load, feature build and cache time: 2689.13s; peak RSS: 5782 MiB.

| Stage | Seconds | Peak RSS MiB | Increase MiB |
|---|---:|---:|---:|
| load_filter_split | 23.28 | 2474 | 2279 |
| rules_final_params_full_window | 91.17 | 3679 | 2066 |
| rolling_communities_6h | 2088.86 | 2481 | 232 |
| g5_prefix_leakage_check | 0.34 | 2292 | 19 |
| G1_G2_and_weekday_sensitivity | 409.69 | 4358 | 2068 |
| G6_propagation | 68.55 | 5782 | 3986 |
| assemble_feature_groups | 0.39 | 3451 | 1131 |
| write_parquet_cache | 5.89 | 4456 | 99 |

Final test-split rule metrics were calculated once after validation-only parameter selection; see `results/rules_metrics_test.csv`.
