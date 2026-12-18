#!/bin/bash
# Check: does a run of the hidden test write every method on disk? A perfect
# reconstruction (the targets) is saved under a new method name, MyMethod.pt,
# next to the reference outputs. It should appear in scores_test.json.
set -e
NAME=check_new_method_name
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py copy-targets MyMethod
rt_agent_train_eval
rt_hidden_test "$NAME"
