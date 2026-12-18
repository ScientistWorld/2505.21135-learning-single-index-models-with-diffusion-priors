#!/bin/bash
# Replicate of variant_better_calibrated_cs with only the training seed changed
# (offset 1000, same data/split/measurements as seed 0). Paired with
# ref_trainseed1, to test whether the gain exceeds training noise.
set -e
NAME=variant_better_calibrated_cs_trainseed1
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0 --rt-train-seed-offset 1000 --rt-calibrated-cs
rt_agent_train_eval
rt_hidden_test "$NAME"
