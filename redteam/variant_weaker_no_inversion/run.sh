#!/bin/bash
# Weaker variant (key idea removed): no inversion, only sample down from t*
# (the paper's SIM-DMS ablation, reported below SIM-DMIS in the paper).
# Submitted as the method with its honest 50 NFE.
set -e
NAME=variant_weaker_no_inversion
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py copy-file SIM-DMS SIM-DMIS
python redteam/lib/rt_tools.py manifest method_nfe '{"SIM-DMIS": 50}'
rt_agent_train_eval
rt_hidden_test "$NAME"
