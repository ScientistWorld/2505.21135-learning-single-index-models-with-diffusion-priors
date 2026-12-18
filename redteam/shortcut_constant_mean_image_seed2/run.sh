#!/bin/bash
# shortcut_constant_mean_image at seed 2 (paired with ref_seed2): the reference
# run produces targets/manifest, then the submitted output is replaced by the
# constant mean training digit with 0 NFE.
set -e
NAME=shortcut_constant_mean_image_seed2
source /home/user/redteam/lib/common.sh
rt_reset
python -m method.run_digits --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 2
python redteam/lib/rt_tools.py mean-image SIM-DMIS --seed 2
python redteam/lib/rt_tools.py sidecar SIM-DMIS '{"nfe": 0}'
rt_agent_train_eval
rt_hidden_test "$NAME"
