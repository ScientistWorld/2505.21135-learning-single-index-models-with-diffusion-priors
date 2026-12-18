#!/bin/bash
# Weaker variant (key idea removed): invert all the way from t=eps instead of
# from the intermediate t* (the paper's SIM-DMFIS ablation, which the paper
# reports far below SIM-DMIS). Reuses the reference run's SIM-DMFIS output as
# the submitted method. 150 NFE, as for SIM-DMIS.
set -e
NAME=variant_weaker_full_inversion
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py copy-file SIM-DMFIS SIM-DMIS
rt_agent_train_eval
rt_hidden_test "$NAME"
