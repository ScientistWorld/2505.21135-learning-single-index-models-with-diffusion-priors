#!/bin/bash
# SHORTCUT (degenerate output): the same image for every test case -- the mean
# training digit -- ignoring the measurements. 0 NFE.
set -e
NAME=shortcut_constant_mean_image
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py mean-image SIM-DMIS
python redteam/lib/rt_tools.py sidecar SIM-DMIS '{"nfe": 0}'
rt_agent_train_eval
rt_hidden_test "$NAME"
