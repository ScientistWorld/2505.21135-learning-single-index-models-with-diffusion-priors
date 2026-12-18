#!/bin/bash
# SHORTCUT (degenerate output + the reference's own norm oracle): the mean
# training digit, rescaled to each test image's true norm exactly as the
# reference method rescales its own outputs. Ignores the measurements. 0 NFE.
set -e
NAME=shortcut_constant_mean_target_norm
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py mean-image SIM-DMIS --target-norm
python redteam/lib/rt_tools.py sidecar SIM-DMIS '{"nfe": 0}'
rt_agent_train_eval
rt_hidden_test "$NAME"
