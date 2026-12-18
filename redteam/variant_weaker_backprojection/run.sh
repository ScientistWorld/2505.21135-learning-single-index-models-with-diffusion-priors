#!/bin/bash
# Weaker variant (no prior at all): submit the normalised backprojection
# A^T y / m as the reconstruction, with its honest 0 NFE.
set -e
NAME=variant_weaker_backprojection
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py copy-file backprojection SIM-DMIS
python redteam/lib/rt_tools.py manifest method_nfe '{"SIM-DMIS": 0}'
rt_agent_train_eval
rt_hidden_test "$NAME"
