#!/bin/bash
# Replicate of variant_better_calibrated_bigger with only the training seed changed
# (offset 2000, same data/split/measurements as seed 0). Paired with
# ref_trainseed2, to test whether the gain exceeds training noise.
set -e
NAME=variant_better_calibrated_bigger_trainseed2
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0 --rt-train-seed-offset 2000 --epochs 200 --rt-hidden 512 --rt-calibrated-cs
rt_agent_train_eval
rt_hidden_test "$NAME"
