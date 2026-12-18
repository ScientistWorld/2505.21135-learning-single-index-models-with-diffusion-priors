#!/bin/bash
# Better variant: calibrated (C_s, C_s') plus the bigger, longer-trained prior.
set -e
NAME=variant_better_calibrated_bigger
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --epochs 200 --seed 0 --rt-hidden 512 --rt-calibrated-cs
rt_agent_train_eval
rt_hidden_test "$NAME"
