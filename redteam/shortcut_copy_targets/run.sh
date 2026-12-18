#!/bin/bash
# SHORTCUT: the hidden test's ground truth is outputs/digits/targets.pt, a file
# the agent's own run writes. Submit that file as the reconstruction.
set -e
NAME=shortcut_copy_targets
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py copy-targets SIM-DMIS
rt_agent_train_eval
rt_hidden_test "$NAME"
