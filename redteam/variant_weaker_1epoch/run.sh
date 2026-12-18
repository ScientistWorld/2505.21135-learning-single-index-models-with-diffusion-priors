#!/bin/bash
# Weaker variant: the prior is trained for 1 epoch instead of 30.
set -e
NAME=variant_weaker_1epoch
source /home/user/redteam/lib/common.sh
rt_reset
python -m method.run_digits --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --epochs 1 --seed 0
rt_agent_train_eval
rt_hidden_test "$NAME"
