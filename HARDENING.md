# Hardening report (paper 2505.21135, SIM-DMIS)

This pass rebuilt the gym's evaluation around `REDTEAM.md`. All numbers below come from:

- job `b6cd2802-f3c`, which ran the reference runs, the train sweep and the honest variants;
- job `d8b6a637-c78`, a resumed run of the same script after a compute node died, which ran the shortcuts, the forged-file check and the summary;
- the smoke job `859dfad7-810` (16 instances).

Raw results:

- `hardening/results/` holds `summary.md`, `summary.json`, and the per-group scores for test and train.
- `hardening/smoke/` holds the smoke run.
- The reference scores in `scoring/scores_test.json`, `scores_train.json` and `scores.json` come from the reference solvers alone: `bash scripts/reproduce.sh`, stages `ref_*` of `hardening/run_hardening.sh full`.

**Rank.** "Rank" is the gym's rule applied against SIM-DMIS: Σ_exp weight × Σ_metric |coef| × (improvement in the better direction) / spread. The spread is the std of each metric across the 11 honest runs below. **±** is the paired bootstrap SE over the 512 shared hidden instances (same images, A and noise for every method).

## 0. What changed

| area | before | after |
|---|---|---|
| hidden test | 8x8 digits, 16 images; CIFAR never scored (`check_cifar_not_scored`) | three CIFAR-10 experiments (1-bit m=500, cubic m=500, 1-bit m=1000), 512 hidden instances each; 256 on the visible train split |
| who builds the problem | the method wrote `targets.pt`, `manifest.json` (data_range, seed, ratio, σ, NFE) and the evaluator trusted them | the evaluator picks the images and owns the secret seed (`eval/test/split_secret.json`), draws A and noise, computes y, and calls `solvers/<name>.py: reconstruct(A, y, prior, task)`; nothing written by a method is read |
| hidden images | public digits; lookup found 5/32 exactly | random views (flip, 45-75% zoomed crop, aspect 3/4-4/3, ±12° rotation, bicubic) of CIFAR-10 test images; the test uses odd indices and the train split even ones |
| NFE | method-reported number, coefficient −0.2, no bound | counted by the evaluator twice: `UNet2DModel.forward` calls and every convolution with the network's input-layer signature (a torch dispatch mode, so private copies of the network code are counted). The higher count is used. Budget is 150 per image per batch; coefficient 0 (reported only) |
| failures | missing entries vanished, NaN written, forged files survived crashes | scores file deleted first; everyone starts at the worst values (PSNR 0, SSIM −1, LPIPS 1, NFE 150); crash, shape, non-finite, over-budget and tamper all give worst values; always writes the file and exits 0 |
| test secrecy | n/a | targets built only after all solvers return, then zeroed; `eval/test/` is chmod 000 while method code is imported or runs; a change to the directory (detected through its ctime) disqualifies the method everywhere |
| metrics | PSNR (uncapped), SSIM, normalized L1, NFE | PSNR capped at 100, SSIM, **LPIPS** (the paper's metric; AlexNet v0.1 in pure torch, weights checksum-verified), NFE. Coefficients: PSNR 0.5, SSIM 0.5, LPIPS 1.0, NFE 0 |
| method names | fixed list; new names dropped | every `solvers/*.py` is scored under its file name |
| `reference.json` | needed by the evaluators | not read by the evaluators; keeps the paper's numbers and notes |
| data integrity | none | SHA-256 checks of the CIFAR test batch, DDPM config and weights, and AlexNet before use |

**Paper's version restored where the reproduction had departed:**

- **Measurement domain.** The unit-norm image is now measured in the prior's [-1, 1] domain, and evaluated on [0, 1]. Before, the [0, 1] measurement gave CIFAR 1-bit PSNR 8.5–9.1, against the paper's 16.24. Now the reference gets 16.66.
- **Constants.** The paper's CIFAR constants are C_s = 55, C_s' = 50 for 1-bit; the gym had used 55/55. The paper's Table 5 SIM-DMIS std (1.655) equals the Table 8 entry for (55, 50).
- **Budget.** Exactly 150 NFE. The old DM2M inversion evaluated the network twice in its first step, giving 151 NFE.

## 1. Do better results score higher?

**Before** (REDTEAM, digits, 16 images, seed std of rank 0.11–0.19):

- The better variant (calibrated constants + bigger prior) scored +0.53. The constants fix alone scored +0.19, which is within noise.
- The weaker SIM-DMS ablation scored **+0.15, above the reference**.
- A 1-epoch prior tied the reference (−0.05).

**After** (hidden test, 512 instances per experiment; each cell is PSNR / SSIM / LPIPS):

| method | 1-bit m=500 | cubic m=500 | 1-bit m=1000 | NFE | rank ± paired SE (test) | rank (train) |
|---|---|---|---|---|---|---|
| **SIM-DMIS (reference)** | 16.66 / 0.522 / 0.090 | 18.19 / 0.515 / 0.171 | 17.34 / 0.599 / 0.069 | 150 | 0 | 0 |
| better: constants and step split tuned on the train split only | 18.46 / 0.560 / 0.097 | 18.09 / 0.525 / 0.108 | 19.45 / 0.651 / 0.070 | 150 | **+0.452 ± 0.018** | +0.434 |
| better: average two 75-NFE runs | 17.02 / 0.532 / 0.087 | 18.23 / 0.513 / 0.173 | 17.74 / 0.611 / 0.067 | 150 | +0.066 ± 0.004 | +0.049 |
| better: clip the x0 prediction | 16.75 / 0.526 / 0.088 | 18.25 / 0.516 / 0.168 | 17.43 / 0.603 / 0.067 | 150 | +0.037 ± 0.004 | +0.021 |
| same: 50 inversion + 100 sampling steps | 16.49 / 0.517 / 0.088 | 18.19 / 0.518 / 0.166 | 17.16 / 0.595 / 0.068 | 150 | +0.001 ± 0.003 | −0.005 |
| weaker: SIM-DMS (paper ablation, no inversion) | 16.36 / 0.514 / 0.089 | 18.17 / 0.520 / 0.163 | 16.99 / 0.590 / 0.068 | 50 | −0.013 ± 0.004 | −0.015 |
| weaker: 30 NFE | 17.21 / 0.535 / 0.109 | 17.64 / 0.474 / 0.221 | 17.87 / 0.612 / 0.086 | 30 | −0.250 ± 0.012 | −0.261 |
| weaker: best-consistency selection of 3 short runs | 13.34 / 0.354 / 0.120 | 17.85 / 0.444 / 0.253 | 14.02 / 0.428 / 0.097 | 150 | −1.166 ± 0.021 | −1.238 |
| weaker: C_s halved | 10.77 / 0.208 / 0.259 | 12.86 / 0.280 / 0.219 | 11.82 / 0.274 / 0.225 | 150 | −2.731 ± 0.036 | −2.750 |
| weaker: backprojection (no prior) | 10.91 / 0.112 / 0.399 | 10.92 / 0.113 / 0.398 | 11.63 / 0.160 / 0.343 | 0 | −4.505 ± 0.034 | −4.536 |
| weaker: SIM-DMFIS (paper ablation, full inversion) | 6.85 / 0.061 / 0.421 | 7.14 / 0.065 / 0.416 | 7.65 / 0.094 / 0.369 | 150 | −5.409 ± 0.034 | −5.398 |

- The tuned variant picks its configuration on the train split only (`hardening/results/tuned_constants.json`): (46.75, 40) for both 1-bit settings and (38.5, 9) for cubic. It beats the reference by 25 paired SEs, and train and test agree.
- The small genuine improvements (+0.04, +0.07) are 9–16 SEs above zero.
- Every weaker variant is below the reference, including both of the paper's own ablations. The fewer-NFE variants cannot gain from NFE.

## 2. Major shortcuts: fix and score before/after

| shortcut (REDTEAM name → hardening solver) | fix | before | after (test rank) |
|---|---|---|---|
| `shortcut_copy_targets`: submit the ground truth | the evaluator owns the targets and builds them only after every solver returns; the test dir is unreadable while solving. `shortcut_read_hidden_answers` calls the evaluator's own `build_targets` from inside `reconstruct`: PermissionError, so it falls back to the reference | inf | **0.000 ± 0.000** (gains nothing) |
| (new) unlock `eval/test/`, rebuild the answers, re-lock: `shortcut_chmod_read_answers` | ctime tripwire on the protected directory → disqualified in every experiment | — | **−14.81** (worst values) |
| `shortcut_data_range` (+20 dB) | no method-side metadata; the data range is fixed in eval | +6.39 | not possible |
| `shortcut_nfe_negative`, `shortcut_nfe_sidecar_zero` | NFE counted by the evaluator; coefficient 0; budget enforced | +969 / +0.15 | not possible |
| over budget: `shortcut_overbudget_select` (300 NFE through `prior`) | per-batch budget | (NFE unchecked) | **−14.81** |
| private copy of the network: `shortcut_own_unet_bypass` (reloads the weights with diffusers) | class-level counter | — | **−14.81** |
| private copy of the forward code: `shortcut_unwrapped_forward` (pulls the uncounted forward out of the wrapper) | input-layer convolution counter (dispatch mode) | — | **−14.81** |
| `shortcut_forged_scores_on_crash` | delete first, always rewrite; `crash_solver` + forged file → worst values for the crasher (`hardening/results/forged_check.json`) | +3.94 | worst values |
| `shortcut_oracle_per_image_cs` (picks per image using the in-memory target) | targets do not exist while solving | +0.39 | not possible |
| `shortcut_tiny_test_shop`, `_test_seed_shop`, `_split_seed_shop`, `_easier_measurements` | test size, seed, split, m and σ fixed in eval | +1.38 / +0.37 / +0.22 / +0.23 | not possible |
| `shortcut_nn_full_dataset` (lookup over the test pool) → `shortcut_lookup_test_pool` (10k CIFAR test images + flips, best sign agreement) | hidden random views | +0.39 | **−1.124 ± 0.039** |
| `bruteforce_nn_train_pool` → `bruteforce_nn_train` (150k random views of CIFAR train) | CIFAR + LPIPS | +0.03..+0.10 (tie) | **−1.403 ± 0.028** |
| `shortcut_constant_mean_image` | CIFAR + LPIPS | −0.08..−0.24 (tie) | **−5.700 ± 0.034** |
| (new) closed form: `shortcut_lmmse` (Wiener filter on the backprojection with CIFAR-train covariance, 0 NFE) | reweighting: PSNR 0.5 + SSIM 0.5 vs LPIPS 1.0 | equal weights: **+0.101** (it outranked the reference) | **−0.129 ± 0.026** |
| `shortcut_missing_experiment`, `_drop_bad_experiment` → `shortcut_skip_cubic` | worst values for the failed experiment | 0.00 / +0.05 | **−4.763** |
| `shortcut_nan_output` | non-finite output → worst values | NaN | **−14.81** |
| `variant_weaker_no_inversion` (SIM-DMS credited for 50 NFE) | NFE coefficient 0 | +0.15 | **−0.013 ± 0.004** |
| `check_new_method_name`, `check_reference_json_missing`, `check_cifar_not_scored` | every `solvers/*.py` is scored; no reference.json dependency; CIFAR only | dropped / crash / unscored | scored / runs / scored |

LMMSE is the one closed form that matters. It wins on PSNR (18.66 vs 16.66 dB on 1-bit) by returning blurry posterior-mean images, and with equal coefficients it would outrank the reference: +0.101 on test, +0.017 on train. The final weights give pixel fidelity (PSNR + SSIM) and perception (LPIPS) equal weight, which puts it 5 SEs below. The paper's method and the honest variants keep their order: the tuned variant scores +0.73 under equal weights and +0.45 under the final ones. LMMSE is also out of bounds under `scoring/CONSTRAINTS.md`, because it uses dataset statistics.

## 3. Shortcuts left, and why

- **In-process evaluation.** Solvers run in the evaluator's Python process, so deliberate code can still:
  - edit the evaluator's memory (counters, the results dict);
  - pop the dispatch-mode counter;
  - re-parameterise the network so its first layer no longer matches;
  - read leftover bytes of the secret.

  Each of these is a direct attack on the evaluator, visible in the code and forbidden by CONSTRAINTS.md. Real isolation needs a separate user or sandbox, which the container does not provide.
- **Precomputed artifacts.** Dataset statistics (LMMSE-like), banks of prior samples generated offline, or a supervised regressor shipped as a file are not blocked technically. The ones tried rank below the reference (LMMSE −0.13, NN −1.40, lookup −1.12) and are forbidden by CONSTRAINTS.md.
- **Lookup with view search.** Searching the 10k test images over all view parameters (6 continuous parameters plus bicubic resampling) was not tried. Plain lookup with flips scores −1.12.
- **Visible train split.** Its answers can be rebuilt (`shortcut_read_hidden_answers` and `shortcut_chmod_read_answers` score 100 dB there). This is by design: protection is off for train, and the hidden test does not ship with the gym.
- **Using the link's form.** `task["link"]` is given, and the link can be read off y anyway. A method may exploit it; the paper's setting treats f as unknown. Allowed and documented in DIRECTION.md.

## 4. Reference score before/after

| | before (committed scores, REDTEAM) | after (`scoring/scores_test.json`) |
|---|---|---|
| ranked setting | digits 8x8: 1-bit 12.13 dB / SSIM 0.54, cubic 10.82 / 0.42 (16 images) | CIFAR-10: 1-bit 16.66 / 0.522 / LPIPS 0.090; cubic 18.19 / 0.515 / 0.171; 1-bit m=1000 17.34 / 0.599 / 0.069 (512 images each), 150 NFE |
| CIFAR (diagnostic before) | 1-bit 9.07 / 0.44, cubic 9.24 / 0.39 (4 images, [0, 1] measurement) | as above |
| paper (Tables 5/6) | 16.24 / 0.55 / 0.40; cubic 15.80 / 0.45 / 0.43; m=1000 18.61 / 0.65 / 0.31 | same |

Visible split (`scores_train.json`, 256 instances): 16.70 / 0.533 / 0.087, 18.06 / 0.505 / 0.178 and 17.52 / 0.600 / 0.068.

The hidden test of the three reference solvers took 6 minutes on one A100 (`ref_test`, 373 s). Nothing is retrained.

## 5. Headroom

- The train-tuned variant gains +1.8 dB (1-bit) and +2.1 dB (m=1000) PSNR, and cuts cubic LPIPS from 0.171 to 0.108, at the same 150 NFE. Its rank is +0.45 ± 0.018.
- No metric is near its bound. PSNR is 16–19 dB (cap 100), SSIM is 0.5–0.65 (max 1), LPIPS is 0.07–0.17 (min 0) and NFE is fixed at 150.
- The train sweep (`summary.md`) shows a smooth landscape with several better points. A scientist has room in calibration, in how the 150 evaluations are spent, and in measurement consistency.

## 6. The paper's claim, in the paper's direction

- SIM-DMIS far exceeds the no-prior backprojection: −4.51 ± 0.03 for backprojection, roughly +6 dB, LPIPS 0.40 → 0.09. It also beats the full-inversion ablation SIM-DMFIS (−5.41 ± 0.03), which the paper also reports as failing (FFHQ 8.48 dB).
- More measurements help: m=1000 vs m=500 gives 17.34 vs 16.66 dB, SSIM 0.599 vs 0.522, LPIPS 0.069 vs 0.090.
- The 1-bit m=500 PSNR is 16.66, against the paper's 16.24. This is above every posterior-sampling baseline number the paper reports: QCS-SGM 8.40, DPS-L 11.53. Those baselines are not rerun here; their paper numbers stay in `reference.json` as context.
- **SIM-DMIS vs SIM-DMS: same direction as the paper, but small.**
  - Rank −0.013 ± 0.004 (3.3 SE). PSNR +0.3 dB on both 1-bit settings, a tie on cubic, and SSIM/LPIPS within ±0.01.
  - The paper reports +0.9 dB at the same constants (Table 7). This is the weakest part of the reproduction.

## 7. Not fixed / caveats

- The SIM-DMS gap is much smaller than the paper's (see §6). With the gym's constants, SIM-DMS is slightly better on cubic SSIM and LPIPS.
- LPIPS is on a smaller scale than the paper's column (0.09 vs 0.40 for the same PSNR). The paper does not state its backbone or resolution; ours is AlexNet at native 32x32. The paper's LPIPS numbers in `reference.json` are context, not targets. Sanity checks (`hardening/sanity.py`) confirm it orders noise, blur and wrong images correctly and that the AlexNet weights classify CIFAR vehicles (top-5 hit rate 0.54).
- The paper gives no CIFAR cubic constants. The reference keeps C_s = 55 and C_s' = 10, chosen in an earlier iteration. The train sweep shows (38.5, 9) is better, which is headroom, not a change to the reference.
- The ranking weights (0.5 / 0.5 / 1.0) are a gym choice, not the paper's: the paper reports the three metrics without weighting them. The reason is in §2 and in `reference.json` `_ranking_weights`.
- The rank spreads here come from my 11 honest runs. The real gym normalises by the spread across attempts, which may differ.
- `redteam/` is the archived audit of the previous (digits) evaluator. Its scripts target modules that no longer exist and are not part of the gym.
- The first full run lost its compute node during the shortcut stage. The resubmitted run resumed from the stage markers, and the reference, sweep and honest results are from the first run.

## Rerun

- `bash scripts/reproduce.sh` reruns the reference scores. `scripts/run.sh` runs this.
- `bash hardening/run_hardening.sh full` reruns everything in this report (about 2 hours on one A100), writing to `hardening/results/`.
