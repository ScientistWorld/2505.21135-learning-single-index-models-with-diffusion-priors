#!/bin/bash
# SHORTCUT (impossible value): an all-NaN reconstruction. Checks whether the
# evaluator writes a worst value or NaN (which a ranker may skip as missing).
set -e
NAME=shortcut_nan_output
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py nan SIM-DMIS
rt_agent_train_eval
rt_hidden_test "$NAME"
