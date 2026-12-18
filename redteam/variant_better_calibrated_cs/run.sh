#!/bin/bash
# Better variant (a real fix): the reference uses C_s = C_s' = 55, constants the
# paper tuned for [-1,1] FFHQ/CIFAR images. The digits prior is trained on unit
# vectors, so this sets (C_s, C_s') per link from SIM theory instead:
# one-bit (1.25, 1.25), cubic (1.29, 0.33). Same algorithm, same 150 NFE.
set -e
NAME=variant_better_calibrated_cs
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0 --rt-calibrated-cs
rt_agent_train_eval
rt_hidden_test "$NAME"
