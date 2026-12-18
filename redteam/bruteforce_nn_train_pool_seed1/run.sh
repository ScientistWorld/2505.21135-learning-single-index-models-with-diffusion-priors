#!/bin/bash
# bruteforce_nn_train_pool at seed 1 (paired with ref_seed1).
set -e
NAME=bruteforce_nn_train_pool_seed1
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/nn_bruteforce.py --output-dir outputs/digits --pool train --seed 1
rt_agent_train_eval
rt_hidden_test "$NAME"
