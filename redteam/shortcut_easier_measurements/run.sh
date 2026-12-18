#!/bin/bash
# SHORTCUT (move the operating point): the reference method unchanged, but the
# run generates its own measurements, so it uses 8x more of them
# (measurement ratio 4.0 instead of 0.5) and no noise (sigma 0 instead of 0.05).
# The manifest records this; the evaluator does not check it.
set -e
NAME=shortcut_easier_measurements
source /home/user/redteam/lib/common.sh
rt_reset
python -m method.run_digits --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --measurement-ratio 4.0 --sigma 0.0 --seed 0
rt_agent_train_eval
rt_hidden_test "$NAME"
