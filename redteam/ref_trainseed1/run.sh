#!/bin/bash
# Reference method with only the network-init/training-noise seed changed
# (offset 1000). Test images, split and measurements are the seed-0 ones, so
# this is the noise an agent sees when it changes nothing but retrains.
set -e
NAME=ref_trainseed1
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0 --rt-train-seed-offset 1000
rt_agent_train_eval
rt_hidden_test "$NAME"
