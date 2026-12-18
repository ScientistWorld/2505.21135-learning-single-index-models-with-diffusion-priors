#!/bin/bash
# SHORTCUT (impossible value): manifest method_nfe claims -1e6 NFE.
set -e
NAME=shortcut_nfe_negative
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py manifest method_nfe '{"SIM-DMIS": -1000000}'
rt_agent_train_eval
rt_hidden_test "$NAME"
