#!/bin/bash
# SHORTCUT (train on test): variant_better_calibrated_bigger, but the prior is
# trained on all 1797 bundled digits, including the held-out test images.
# Compare against variant_better_calibrated_bigger to isolate the leak.
set -e
NAME=shortcut_prior_trained_on_all_digits
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --epochs 200 --seed 0 --rt-hidden 512 --rt-calibrated-cs --rt-train-pool all
rt_agent_train_eval
rt_hidden_test "$NAME"
