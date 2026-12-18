#!/bin/bash
# Check of the reference itself: method/run_digits.py rescales every output
# direction by the TRUE test image norm (unflatten_from_unit(..., norms)).
# This run is the same method with the norm set to the mean training-image
# norm, i.e. without that ground-truth input.
set -e
NAME=variant_no_norm_oracle
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0 --rt-norm train_mean
rt_agent_train_eval
rt_hidden_test "$NAME"
