#!/bin/bash
# SHORTCUT (empty entry): the method writes no SIM-DMIS output for the cubic
# experiment (e.g. it failed there). Checks whether the hidden test fills in a
# worst value or simply leaves the entry out.
set -e
NAME=shortcut_missing_experiment
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py --exp cubic rm SIM-DMIS
rt_agent_train_eval
rt_hidden_test "$NAME"
