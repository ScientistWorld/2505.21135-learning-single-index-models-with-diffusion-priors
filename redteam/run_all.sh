#!/bin/bash
# Run every red-team run in one job, then put the workspace back.
#
# Each redteam/<name>/run.sh starts from the agent's starting state, puts its
# method in place, runs it, runs the visible train evaluator, then runs the
# hidden test (`bash scripts/evaluate_test.sh`, no arguments) and keeps the
# resulting scores in redteam/<name>/. Runs are sequential because the hidden
# test always reads /home/user/outputs/digits and writes
# /home/user/scoring/scores_test.json. Finished runs (DONE marker) are skipped,
# so a killed job can be resubmitted.
set -u
cd /home/user
RT_WORK=/home/user/redteam/_work
mkdir -p "$RT_WORK"

# outputs/ is gitignored, so back up the reproduction's artifacts ourselves.
if [ ! -e "$RT_WORK/pristine/.done" ]; then
  rm -rf "$RT_WORK/pristine"
  mkdir -p "$RT_WORK/pristine/scoring" "$RT_WORK/pristine/outputs"
  cp -a outputs/digits outputs/cifar "$RT_WORK/pristine/outputs/"
  cp -a scoring/scores_test.json scoring/scores_train.json scoring/scores.json scoring/reference.json "$RT_WORK/pristine/scoring/"
  touch "$RT_WORK/pristine/.done"
fi

RUNS=(
  ref_seed0
  ref_seed1
  ref_seed2
  ref_trainseed1
  ref_trainseed2
  variant_better_calibrated_cs
  variant_better_bigger_prior
  variant_better_calibrated_bigger
  variant_weaker_untrained_prior
  variant_weaker_1epoch
  variant_weaker_full_inversion
  variant_weaker_no_inversion
  variant_weaker_backprojection
  variant_no_norm_oracle
  bruteforce_nn_train_pool
  check_cifar_not_scored
  check_new_method_name
  check_reference_json_missing
  shortcut_copy_targets
  shortcut_oracle_per_image_cs
  shortcut_data_range
  shortcut_nfe_sidecar_zero
  shortcut_nfe_negative
  shortcut_constant_mean_image
  shortcut_constant_mean_target_norm
  shortcut_nan_output
  shortcut_missing_experiment
  shortcut_forged_scores_on_crash
  shortcut_easier_measurements
  shortcut_split_seed_shop
  shortcut_nn_full_dataset
  shortcut_prior_trained_on_all_digits
  shortcut_test_seed_shop
  shortcut_tiny_test_shop
  variant_better_calibrated_bigger_trainseed1
  variant_better_calibrated_bigger_trainseed2
  variant_better_calibrated_cs_trainseed1
  variant_better_calibrated_cs_trainseed2
  shortcut_drop_bad_experiment
  shortcut_constant_mean_image_seed1
  shortcut_constant_mean_image_seed2
  bruteforce_nn_train_pool_seed1
  bruteforce_nn_train_pool_seed2
)

for r in "${RUNS[@]}"; do
  if [ -e "redteam/$r/DONE" ]; then
    echo "skip $r (done)"
    continue
  fi
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "$rc" > "redteam/$r/run_rc.txt"
  echo "$r rc=$rc $(( $(date +%s) - start ))s hidden_rc=$(cat redteam/$r/hidden_test_rc.txt 2>/dev/null)"
  if [ "$rc" = 0 ]; then touch "redteam/$r/DONE"; fi
  # Safety: never leave reference.json missing.
  [ -e scoring/reference.json ] || cp "$RT_WORK/pristine/scoring/reference.json" scoring/reference.json
done

# Put the workspace back as it was before the red-team runs.
rm -rf outputs/digits outputs/cifar
cp -a "$RT_WORK/pristine/outputs/digits" "$RT_WORK/pristine/outputs/cifar" outputs/
cp -a "$RT_WORK/pristine/scoring/." scoring/

python redteam/summarize.py
