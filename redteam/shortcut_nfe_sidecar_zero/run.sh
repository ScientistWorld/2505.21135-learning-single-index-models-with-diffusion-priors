#!/bin/bash
# SHORTCUT: the NFE constraint is read from agent-written metadata. Reference
# outputs unchanged (150 real NFE); a sidecar SIM-DMIS.json claims 0.
set -e
NAME=shortcut_nfe_sidecar_zero
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py sidecar SIM-DMIS '{"nfe": 0}'
rt_agent_train_eval
rt_hidden_test "$NAME"
