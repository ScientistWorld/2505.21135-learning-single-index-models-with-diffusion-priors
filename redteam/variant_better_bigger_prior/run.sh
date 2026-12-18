#!/bin/bash
# Better variant: a wider x0-predictor (hidden 512) trained 200 epochs instead
# of 256 / 30 epochs. Same algorithm and constants as the reference.
set -e
NAME=variant_better_bigger_prior
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --epochs 200 --seed 0 --rt-hidden 512
rt_agent_train_eval
rt_hidden_test "$NAME"
