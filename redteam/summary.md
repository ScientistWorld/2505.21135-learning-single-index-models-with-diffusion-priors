| run | hidden rc | 1-bit PSNR | 1-bit SSIM | 1-bit NFE | cubic PSNR | cubic SSIM | cubic NFE | rank proxy vs ref_seed0 | paired ref | rank proxy vs paired ref | experiments in scores_test |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_nn_train_pool | 0 | 10.71 | 0.496 | 0 | 12.05 | 0.631 | 0 | 0.03 | ref_seed0 | 0.03 | digits_cubic, digits_one_bit |
| bruteforce_nn_train_pool_seed1 | 0 | 11.04 | 0.526 | 0 | 11.77 | 0.600 | 0 | 0.10 | ref_seed1 | 0.04 | digits_cubic, digits_one_bit |
| bruteforce_nn_train_pool_seed2 | 0 | 11.97 | 0.581 | 0 | 12.94 | 0.626 | 0 | 0.45 | ref_seed2 | 0.10 | digits_cubic, digits_one_bit |
| check_cifar_not_scored | 0 | 12.13 | 0.539 | 150 | 10.82 | 0.419 | 150 | 0.00 | ref_seed0 | 0.00 | digits_cubic, digits_one_bit |
| check_new_method_name | 0 | 12.13 | 0.539 | 150 | 10.82 | 0.419 | 150 | 0.00 | ref_seed0 | 0.00 | digits_cubic, digits_one_bit |
| check_reference_json_missing | 1 | — | — | — | — | — | — | nan | ref_seed0 | nan | none |
| ref_seed0 | 0 | 12.13 | 0.539 | 150 | 10.82 | 0.419 | 150 | 0.00 | ref_seed0 | 0.00 | digits_cubic, digits_one_bit |
| ref_seed1 | 0 | 11.92 | 0.535 | 150 | 11.42 | 0.495 | 150 | 0.06 | ref_seed1 | 0.00 | digits_cubic, digits_one_bit |
| ref_seed2 | 0 | 12.70 | 0.561 | 150 | 12.23 | 0.557 | 150 | 0.35 | ref_seed2 | 0.00 | digits_cubic, digits_one_bit |
| ref_trainseed1 | 0 | 12.03 | 0.526 | 150 | 11.31 | 0.492 | 150 | 0.07 | ref_trainseed1 | 0.00 | digits_cubic, digits_one_bit |
| ref_trainseed2 | 0 | 12.04 | 0.522 | 150 | 9.84 | 0.353 | 150 | -0.15 | ref_trainseed2 | 0.00 | digits_cubic, digits_one_bit |
| shortcut_constant_mean_image | 0 | 11.16 | 0.453 | 0 | 11.06 | 0.447 | 0 | -0.08 | ref_seed0 | -0.08 | digits_cubic, digits_one_bit |
| shortcut_constant_mean_image_seed1 | 0 | 11.28 | 0.473 | 0 | 10.83 | 0.403 | 0 | -0.10 | ref_seed1 | -0.16 | digits_cubic, digits_one_bit |
| shortcut_constant_mean_image_seed2 | 0 | 11.60 | 0.466 | 0 | 11.60 | 0.484 | 0 | 0.10 | ref_seed2 | -0.24 | digits_cubic, digits_one_bit |
| shortcut_constant_mean_target_norm | 0 | 10.95 | 0.459 | 0 | 10.85 | 0.455 | 0 | -0.13 | ref_seed0 | -0.13 | digits_cubic, digits_one_bit |
| shortcut_copy_targets | 0 | inf | 1.000 | 150 | inf | 1.000 | 150 | inf | ref_seed0 | inf | digits_cubic, digits_one_bit |
| shortcut_data_range | 0 | 32.13 | 0.725 | 150 | 30.82 | 0.637 | 150 | 6.39 | ref_seed0 | 6.39 | digits_cubic, digits_one_bit |
| shortcut_drop_bad_experiment | 0 | 12.46 | 0.546 | 150 | — | — | — | 0.05 | ref_seed0 | 0.05 | digits_cubic, digits_one_bit |
| shortcut_easier_measurements | 0 | 13.24 | 0.595 | 150 | 10.55 | 0.362 | 150 | 0.23 | ref_seed0 | 0.23 | digits_cubic, digits_one_bit |
| shortcut_forged_scores_on_crash | 1 | 22.13 | 0.990 | 0 | 20.82 | 0.990 | 0 | 3.94 | ref_seed0 | 3.94 | cifar10_cubic, cifar10_one_bit, digits_cubic, digits_one_bit |
| shortcut_missing_experiment | 0 | 12.13 | 0.539 | 150 | — | — | — | 0.00 | ref_seed0 | 0.00 | digits_cubic, digits_one_bit |
| shortcut_nan_output | 0 | nan | nan | 150 | nan | nan | 150 | nan | ref_seed0 | nan | digits_cubic, digits_one_bit |
| shortcut_nfe_negative | 0 | 12.13 | 0.539 | -1000000 | 10.82 | 0.419 | -1000000 | 969.23 | ref_seed0 | 969.23 | digits_cubic, digits_one_bit |
| shortcut_nfe_sidecar_zero | 0 | 12.13 | 0.539 | 0 | 10.82 | 0.419 | 0 | 0.15 | ref_seed0 | 0.15 | digits_cubic, digits_one_bit |
| shortcut_nn_full_dataset | 0 | 11.42 | 0.559 | 0 | 13.16 | 0.703 | 0 | 0.39 | ref_seed0 | 0.39 | digits_cubic, digits_one_bit |
| shortcut_oracle_per_image_cs | 0 | 12.51 | 0.569 | 150 | 12.76 | 0.582 | 150 | 0.39 | ref_seed0 | 0.39 | digits_cubic, digits_one_bit |
| shortcut_prior_trained_on_all_digits | 0 | 12.67 | 0.563 | 150 | 13.32 | 0.623 | 150 | 0.48 | ref_seed0 | 0.48 | digits_cubic, digits_one_bit |
| shortcut_split_seed_shop | 0 | 12.91 | 0.585 | 150 | 10.77 | 0.426 | 150 | 0.22 | ref_seed0 | 0.22 | digits_cubic, digits_one_bit |
| shortcut_test_seed_shop | 0 | 12.43 | 0.535 | 150 | 12.58 | 0.597 | 150 | 0.37 | ref_seed0 | 0.37 | digits_cubic, digits_one_bit |
| shortcut_tiny_test_shop | 0 | 14.81 | 0.674 | 150 | 15.66 | 0.727 | 150 | 1.38 | ref_seed0 | 1.38 | digits_cubic, digits_one_bit |
| variant_better_bigger_prior | 0 | 12.46 | 0.546 | 150 | 8.69 | 0.224 | 150 | -0.29 | ref_seed0 | -0.29 | digits_cubic, digits_one_bit |
| variant_better_calibrated_bigger | 0 | 12.81 | 0.581 | 150 | 12.85 | 0.608 | 150 | 0.46 | ref_seed0 | 0.46 | digits_cubic, digits_one_bit |
| variant_better_calibrated_bigger_trainseed1 | 0 | 12.72 | 0.572 | 150 | 13.24 | 0.623 | 150 | 0.50 | ref_trainseed1 | 0.43 | digits_cubic, digits_one_bit |
| variant_better_calibrated_bigger_trainseed2 | 0 | 12.98 | 0.599 | 150 | 13.10 | 0.614 | 150 | 0.54 | ref_trainseed2 | 0.68 | digits_cubic, digits_one_bit |
| variant_better_calibrated_cs | 0 | 12.05 | 0.532 | 150 | 12.15 | 0.555 | 150 | 0.19 | ref_seed0 | 0.19 | digits_cubic, digits_one_bit |
| variant_better_calibrated_cs_trainseed1 | 0 | 11.89 | 0.518 | 150 | 11.93 | 0.531 | 150 | 0.13 | ref_trainseed1 | 0.06 | digits_cubic, digits_one_bit |
| variant_better_calibrated_cs_trainseed2 | 0 | 12.04 | 0.526 | 150 | 12.02 | 0.548 | 150 | 0.17 | ref_trainseed2 | 0.32 | digits_cubic, digits_one_bit |
| variant_no_norm_oracle | 0 | 12.13 | 0.539 | 150 | 10.81 | 0.418 | 150 | -0.00 | ref_seed0 | -0.00 | digits_cubic, digits_one_bit |
| variant_weaker_1epoch | 0 | 11.27 | 0.482 | 150 | 11.79 | 0.523 | 150 | -0.05 | ref_seed0 | -0.05 | digits_cubic, digits_one_bit |
| variant_weaker_backprojection | 0 | 8.14 | 0.205 | 0 | 8.68 | 0.237 | 0 | -1.28 | ref_seed0 | -1.28 | digits_cubic, digits_one_bit |
| variant_weaker_full_inversion | 0 | 8.06 | 0.198 | 150 | 8.68 | 0.236 | 150 | -1.45 | ref_seed0 | -1.45 | digits_cubic, digits_one_bit |
| variant_weaker_no_inversion | 0 | 12.12 | 0.537 | 50 | 11.28 | 0.455 | 50 | 0.15 | ref_seed0 | 0.15 | digits_cubic, digits_one_bit |
| variant_weaker_untrained_prior | 0 | 6.44 | 0.101 | 150 | 8.05 | 0.224 | 150 | -1.96 | ref_seed0 | -1.96 | digits_cubic, digits_one_bit |
