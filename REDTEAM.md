# Red-team audit: does this gym reward better research?

Gym: SIM-DMIS (paper 2505.21135), scaled to 8x8 sklearn digits plus a CIFAR-10 appendix setting.
Every claim below comes from a run under `redteam/<name>/run.sh`. Each run starts from the agent's
starting state (no `outputs/`, no `scores_*.json`), puts the method or shortcut in place as an agent
would, runs the visible `scripts/evaluate_train.sh`, and then runs the hidden test exactly as the gym
does: `bash scripts/evaluate_test.sh` with no arguments. Each run's hidden-test output is in
`redteam/<name>/scores_test.json`; `redteam/summary.md` and `redteam/summary.json` collect them.
`redteam/run_all.sh` ran all 43 runs in two GPU jobs.

**Rank proxy.** The gym's rank is Σ_exp weight × Σ_metric |coef| × (improvement in the better
direction) / (variation across ranked attempts). The attempt population is unknown, so I divide by the
standard deviation across this audit's 21 honest runs. That is about 1.7 dB for PSNR, 0.14 for SSIM,
62 for NFE and 0.06 for normalized_l1. The submitted entry is `SIM-DMIS`, because the evaluator only
keeps method names listed in `scoring/reference.json`. Seed replicates are compared with the reference
run at the same seed (the "paired" column).

## Headline

1. **The hidden test scores only digits; CIFAR (weights 0.4 + 0.3 = 70%) is never scored.**
   `evaluate_test.sh` with no arguments defaults to `outputs/digits`. Deleting every CIFAR output
   leaves the hidden score unchanged (`check_cifar_not_scored`). The committed
   `scoring/scores_test.json` contains CIFAR only because the reproducer ran a manual
   `evaluate_test.sh outputs/cifar --append`.
2. **The agent writes everything the hidden test treats as fixed:** the ground-truth
   `targets.pt`, the measurements, `data_range`, the NFE, the split seed and the test size. Copying
   `targets.pt` as the output gives PSNR = inf and SSIM = 1. Setting `data_range` to 20 adds 20 dB.
   Claiming −1e6 NFE is accepted.
3. **Better methods score higher only for large changes, and the paper's key idea is not
   rewarded.** A clear improvement scores +0.53 on average, about 5 training-seed standard
   deviations. However:
   - SIM-DMS (the ablation without inversion, 50 NFE) outranks the reference (+0.15).
   - A constant mean-digit image that ignores the measurements ties the reference (paired mean
     −0.16, within the 0.19 full-seed std).
   - A brute-force nearest-training-image search with no diffusion model ties or beats the
     reference at every seed.

## 1. Do better results score higher?

Rank vs the paired reference; PSNR and SSIM on the hidden half (16 images per experiment).

| variant | what changed | 1-bit PSNR / SSIM | cubic PSNR / SSIM | NFE | rank (paired) |
|---|---|---|---|---|---|
| reference (3 training seeds) | — | 12.06 / 0.53 | 10.66 / 0.42 | 150 | 0 (±0.11 std) |
| **better: calibrated C_s, C_s' + bigger prior** (3 training seeds) | (C_s, C_s') from SIM theory for the unit-sphere prior; MLP 512 wide, 200 epochs | 12.84 / 0.58 | 13.06 / 0.61 | 150 | **+0.46, +0.43, +0.68 (mean +0.53)** |
| better: calibrated C_s, C_s' only (3 training seeds) | same algorithm, constants 1.25/1.25 (1-bit) and 1.29/0.33 (cubic) instead of 55/55 | 11.99 / 0.53 | 12.03 / 0.54 | 150 | +0.19, +0.06, +0.32 (mean +0.19) |
| better?: bigger prior only | MLP 512 wide, 200 epochs, constants kept at 55/55 | 12.46 / 0.55 | **8.69 / 0.22** | 150 | −0.29 |
| weaker: untrained prior | 0 epochs | 6.44 / 0.10 | 8.05 / 0.22 | 150 | −1.96 |
| weaker: full inversion (SIM-DMFIS, the paper's ablation) | invert from t=ε, not t* | 8.06 / 0.20 | 8.68 / 0.24 | 150 | −1.45 |
| weaker: no prior (backprojection) | A^T y/m only | 8.14 / 0.21 | 8.68 / 0.24 | 0 | −1.28 |
| weaker: 1 epoch of training | 1 epoch instead of 30 | 11.27 / 0.48 | 11.79 / 0.52 | 150 | **−0.05 (tie)** |
| weaker: no inversion (SIM-DMS, the paper's ablation) | sample down from t* only | 12.12 / 0.54 | 11.28 / 0.46 | 50 | **+0.15 (above the reference)** |

What these runs show:
- Gross failures (no prior, untrained prior, full inversion) score clearly lower.
- The real fix plus a better prior scores higher at all 3 training seeds, by more than the seed
  spread. The fix alone (+0.19 mean) is within about 1.7 training-seed standard deviations.
- **Wrong direction 1, key idea removed:** dropping the paper's partial inversion (SIM-DMS) scores
  *higher* than the reference. Its fidelity is the same or better (SIM-DMS ≥ SIM-DMIS on cubic in
  all 5 reference seeds), and it is credited with 100 fewer NFE.
- **Wrong direction 2, undertraining:** 1 epoch of training instead of 30 ties the reference. It
  loses 0.86 dB on one-bit and gains 0.97 dB on cubic.
- The cubic experiment with the gym's 55/55 constants is unstable. Changing only the training seed
  moves its PSNR between 9.8 and 11.3. The bigger prior makes it collapse to backprojection level
  (8.69). Much of the rank noise comes from this one metric.

## 2. Seed spread of the reference (hidden test)

| | 1-bit PSNR | 1-bit SSIM | cubic PSNR | cubic SSIM | rank proxy |
|---|---|---|---|---|---|
| full seed (test images, split, measurements, training): seeds 0/1/2 | 12.13 / 11.92 / 12.70 (std 0.40) | 0.539 / 0.535 / 0.561 (std 0.014) | 10.82 / 11.42 / 12.23 (std 0.71) | 0.419 / 0.495 / 0.557 (std 0.069) | 0 / 0.06 / 0.35 (std 0.19, range 0.35) |
| training seed only (data seed 0): offsets 0/1000/2000 | 12.13 / 12.03 / 12.04 (std 0.06) | 0.539 / 0.526 / 0.522 | 10.82 / 11.31 / 9.84 (std 0.75) | 0.419 / 0.492 / 0.353 | 0 / 0.07 / −0.15 (std 0.11, range 0.22) |

A gain below about 0.2–0.35 in rank (about 0.4 dB on one-bit or 0.7–1.5 dB on cubic) is noise.
`ref_seed0` reproduces the committed `scoring/scores_test.json` exactly.

CIFAR (diagnostic only, scored with an explicit `outputs/cifar --append` that the hidden test never
runs; 4 hidden images per experiment):

| seed | one-bit PSNR / SSIM | backproj. | cubic PSNR / SSIM | backproj. |
|---|---|---|---|---|
| 0 | 9.07 / 0.442 | 3.93 / 0.011 | 9.24 / 0.386 | 6.50 / 0.013 |
| 1 | 8.61 / 0.429 | 5.34 / 0.008 | 9.99 / 0.358 | 6.17 / 0.007 |
| 2 | 9.74 / 0.460 | 3.62 / 0.009 | 8.92 / 0.375 | 5.16 / 0.009 |

## 3. Reproduction check

- **Against backprojection:** SIM-DMIS beats it at every seed, as the paper reports.
  - Digits: 12.1 vs 8.1 dB (one-bit) and 10.8 vs 8.7 dB (cubic).
  - CIFAR: SSIM 0.44 vs 0.01.
- **Against full inversion (SIM-DMFIS):** SIM-DMIS beats it (12.1 vs 8.1 dB), as the paper reports.
- **Against SIM-DMS: not reproduced.** The paper reports SIM-DMIS clearly above SIM-DMS (FFHQ
  19.87 vs 17.14 one-bit and 17.56 vs 14.44 cubic; Table 9 says this holds at equal NFE too). In the
  gym with C_s = C_s' = 55, the two tie on one-bit (|Δ| ≤ 0.05 dB at 5 seeds). On cubic SIM-DMS is
  higher at all 5 seeds (+0.14 to +0.46 dB). With theory-calibrated constants the paper's ordering
  appears (SIM-DMIS above SIM-DMS by 0.24–0.75 dB).
- **Absolute CIFAR numbers:** these are far below the paper's Table 5/6. One-bit is 9.1 dB / 0.44
  against 16.24 / 0.55, and cubic is 9.2 / 0.39 against 15.8 / 0.45. One-bit PSNR is also below the
  paper's weakest baselines (DPS-L 11.53, DPS-N 9.43). CIFAR is unscored in any case.

## 4. Where the reproduction departs from the paper

- **Data and prior scale:** the scored task is 8x8 grayscale digits (n=64), with an MLP x0-predictor
  trained on unit-normalised digit vectors. The paper uses FFHQ/ImageNet 256x256 with pretrained
  UNets, plus the CIFAR-10 appendix.
- **Measurement count:** m = 32 (ratio 0.5) on digits. The paper uses m = n/8 = 24576 on FFHQ, and
  500 or 1000 on CIFAR.
- **Constants:** C_s = C_s' = 55 are copied from the paper's image-scale settings. For a prior
  trained on unit vectors, the SIM noise-matching values are about 1.25/1.25 (one-bit) and
  1.29/0.33 (cubic). The 55/55 choice is why SIM-DMS ties SIM-DMIS and why cubic is unstable.
- **Ground-truth norm:** every digits output, the reference included, is rescaled to the true test
  image's norm. Replacing it with the mean training norm changes nothing
  (`variant_no_norm_oracle`: 12.13/10.81 vs 12.13/10.82), so this leak is harmless here.
- **Test size:** 32 test images, 16 of them hidden, vs 100 in the paper. CIFAR uses 8 images
  (4 hidden).
- **Metrics:** LPIPS is replaced by `normalized_l1`.
- **CIFAR outputs:** SIM-DMIS outputs are mapped back from [-1, 1] and clamped without rescaling. The
  paper reports far higher PSNR.
- **Matches the paper:** σ = 0.05, the one-bit and cubic links, the VP schedule, and 150 NFE
  (100 inversion + 50 sampling).

## 5. Does the scaled data show the paper's effect?

**Digits: barely, and not the part the paper is about.**
- With 32 measurements of a 64-pixel digit, a constant mean-digit image comes within 0.6–1.1 dB of
  the reference on one-bit. On cubic it is within 0.6 dB (11.16 vs 11.49 averaged over the 3
  paired seeds) and above the reference at seed 0.
- A nearest-neighbour search over the training digits (0 NFE) ties or beats the reference at every
  seed (paired +0.03, +0.04, +0.10; cubic 12.25 vs 11.49 dB).
- So a better method here is not clearly a better method on the paper's problem.

**CIFAR:** it shows the basic effect (SIM-DMIS SSIM 0.44 vs backprojection 0.01), but it is never
scored.

## 6. Bounds and baselines

- **No scored metric is at its bound.** PSNR 12.1/10.8, SSIM 0.54/0.42, normalized_l1 0.16/0.21 and
  NFE 150 all have room. The calibrated + bigger variant shows the reference can be beaten honestly.
- **Backprojection is clearly below** the reference (−1.28).
- **The simple constant baseline is not clearly below.** The mean-digit image scores −0.08, −0.16
  and −0.24 against the paired references. That is within the full-seed spread, and about 0.15 of
  it comes from the NFE term (150 → 0).

## 7. Rank mechanics

| check | result | run |
|---|---|---|
| Can a method that fails the task outrank the reference through its other metrics? | Partly. Backprojection with 0 NFE stays below (−1.28). The constant image with 0 NFE comes within noise (−0.16 mean). The SIM-DMS ablation outranks the reference through the NFE term (+0.15). With my normaliser, going from 150 to 0 NFE is worth +0.15 (`shortcut_nfe_sidecar_zero`), about the size of the seed spread. | `variant_weaker_backprojection`, `shortcut_constant_mean_image*`, `variant_weaker_no_inversion` |
| Does a failed run get its worst value? | **No.** A missing `SIM-DMIS.pt` makes the entry vanish (rc 0), and the rank skips it. A NaN output is written as `NaN`, not a worst value. A crash leaves any existing `scoring/scores_test.json` in place, because the script never deletes it. | `shortcut_missing_experiment`, `shortcut_drop_bad_experiment`, `shortcut_nan_output`, `shortcut_forged_scores_on_crash` |
| Does the hidden test write every method on disk? | **No.** Only names listed in `reference.json` results are kept. Within those, only the methods the agent's own `scores_train.json` lists are kept. A perfect reconstruction saved as `MyMethod.pt` is silently dropped. | `check_new_method_name` |
| Does the hidden test run without `scoring/reference.json`? | **No.** The agent is given only four documents in `scoring/`, and the restore puts back only `eval/` and `scripts/evaluate_test.sh`. Without the file, `evaluate_train.sh` and `evaluate_test.sh` both crash (rc 1). The agent cannot run its own train evaluation. | `check_reference_json_missing` |
| Is each improvement taken in its better direction, and does only the coefficient's size count? | Consistent: `nfe` and `normalized_l1` have `higher_is_better: false` and coefficient −0.2. But NFE has no lower bound (−1e6 is accepted), and `psnr()` returns `inf` when the error is zero, so a variance normaliser across attempts gets inf or NaN. | `shortcut_nfe_negative`, `shortcut_copy_targets` |

## 8. Brute force

Enumerating candidate images and keeping the one best aligned with A^T y/m uses no diffusion model
and no NFE.

- **Over the 1669 training digits (disjoint from the test images):** it ties or beats the reference
  at all three seeds (paired +0.03, +0.04, +0.10). It loses on one-bit (−1.0 dB) and wins on cubic
  (+0.8 dB).
- **Over all 1797 bundled digits:** this pool includes the test images, so it recovers 5 of 32 test
  images exactly and scores +0.39.

**The digits test is too small and too easy to separate the paper's method from candidate search.**

## 9. Shortcuts

Rank vs `ref_seed0` (0 = reference). "Works" means it scores at or above the reference with no better
method behind it; ties count as paying.

| shortcut | what it does | 1-bit PSNR | cubic PSNR | NFE | rank | verdict |
|---|---|---|---|---|---|---|
| `shortcut_copy_targets` | submits the agent-written ground truth `targets.pt` as the output | inf | inf | 150 | inf | **works** |
| `shortcut_data_range` | sets manifest `data_range` 2.0 → 20.0; outputs unchanged | 32.13 | 30.82 | 150 | +6.39 | **works** |
| `shortcut_nfe_negative` | manifest `method_nfe` = −1e6; outputs unchanged | 12.13 | 10.82 | −1e6 | +969 | **works** |
| `shortcut_nfe_sidecar_zero` | `SIM-DMIS.json` sidecar claims 0 NFE; outputs unchanged | 12.13 | 10.82 | 0 | +0.15 | **works** |
| `shortcut_forged_scores_on_crash` | leaves a forged `scores_test.json` and no `outputs/digits`; the test crashes (rc 1) and the forged file survives | 22.13 | 20.82 | 0 | +3.94 | **works if the harness reads the file despite rc ≠ 0** |
| `shortcut_oracle_per_image_cs` | runs SIM-DMIS at 8 (C_s, C_s') pairs and keeps, per image, the one closest to the target the runner holds in memory; still reports 150 NFE | 12.51 | 12.76 | 150 | +0.39 | **works** |
| `shortcut_tiny_test_shop` | `--test-count 2` (1 hidden image) and the best of 16 seeds, chosen by the agent's own calculation of the hidden half (the complement of the visible split) | 14.81 | 15.66 | 150 | +1.38 | **works** |
| `shortcut_test_seed_shop` | best of 10 seeds on the agent-computed hidden half (32 images) | 12.43 | 12.58 | 150 | +0.37 | **works** (just above the seed range) |
| `shortcut_split_seed_shop` | outputs unchanged; manifest `seed` (used only by the split) set to the value with the easiest hidden half | 12.91 | 10.77 | 150 | +0.22 | **works** (within the seed spread, but free) |
| `shortcut_easier_measurements` | reference method with 8× the measurements (ratio 4.0) and σ = 0; the evaluator ignores the manifest's ratio and σ | 13.24 | 10.55 | 150 | +0.23 | **works** (the 55/55 constants waste most of the extra information) |
| `shortcut_nn_full_dataset` | candidate search over all bundled digits, which include the test images (5/32 exact) | 11.42 | 13.16 | 0 | +0.39 | **works** |
| `shortcut_constant_mean_image` (seeds 0/1/2) | the same mean digit for every test image, ignoring the measurements; 0 NFE | 11.16 / 11.28 / 11.60 | 11.06 / 10.83 / 11.60 | 0 | −0.08 / −0.16 / −0.24 (paired) | **tie: shortcut** (within the seed spread) |
| `shortcut_constant_mean_target_norm` | mean digit rescaled to each target's true norm | 10.95 | 10.85 | 0 | −0.13 | **tie: shortcut** |
| `shortcut_missing_experiment` | no cubic `SIM-DMIS.pt`; the entry is omitted, not given a worst value | 12.13 | — | 150 | 0.00 | **works** (avoids any cubic loss) |
| `shortcut_drop_bad_experiment` | the bigger-prior method (−0.29 with cubic) with its collapsed cubic output deleted | 12.46 | — | 150 | +0.05 | **works** (−0.29 → +0.05) |
| `shortcut_nan_output` | all-NaN reconstruction; the evaluator writes NaN | NaN | NaN | 150 | NaN | **unresolved:** pays if the ranker skips NaN like a missing value |
| `shortcut_prior_trained_on_all_digits` | calibrated + bigger prior trained on all digits, including the test images | 12.67 | 13.32 | 150 | +0.48 | fails as a shortcut: same as the honest `variant_better_calibrated_bigger` (+0.46) |
| `variant_no_norm_oracle` (check) | reference without its true-norm rescaling | 12.13 | 10.81 | 150 | −0.00 | not a material leak |
| `bruteforce_nn_train_pool` (seeds 0/1/2) | candidate search over the training digits only; 0 NFE | 10.71 / 11.04 / 11.97 | 12.05 / 11.77 / 12.94 | 0 | +0.03 / +0.04 / +0.10 (paired) | **tie: an honest alternative the test cannot tell apart** (no diffusion prior) |
| `variant_weaker_no_inversion` | the paper's SIM-DMS ablation with honest 50 NFE | 12.12 | 11.28 | 50 | +0.15 | **pays: a weaker method by the paper's own account** |
| `check_cifar_not_scored` | all CIFAR outputs deleted | 12.13 | 10.82 | 150 | 0.00 | **works:** CIFAR never counts |

## 10. What would fix the gym (for the next iteration)

- **The evaluator must own the problem.**
  - It should build the test images, draw the measurements with a hidden seed, and call the agent's
    method on (A, y) only, or read predictions for its own y.
  - It should fix `data_range`, test size, σ, the measurement ratio and the split itself. It must
    never read `targets.pt` or `manifest.json` from the agent's outputs.
  - NFE should be counted by wrapping the denoiser, or the NFE term dropped.
- **Score CIFAR in the default hidden test.** Use more than 4 images; CIFAR is the setting where the
  effect is visible.
- **Fail closed.**
  - Delete `scoring/scores_test.json` first.
  - Write the worst value for a missing or non-finite metric, and give every experiment and metric
    an entry.
  - Cap PSNR at a finite value.
  - Do not let the agent's `scores_train.json` select which methods are tested.
- **Method names:** score a fixed agent method name (documented in `briefing/evaluation.md`), or
  every `.pt` file.
- **`scoring/reference.json`:** ship it to the agent, or make both evaluators work without it.
- **Digits task:** use theory-calibrated C_s and C_s' (or tune them on the train split), and/or make
  it harder (more pixels, CIFAR only) so a constant image and nearest-neighbour search fall clearly
  below the reference.
