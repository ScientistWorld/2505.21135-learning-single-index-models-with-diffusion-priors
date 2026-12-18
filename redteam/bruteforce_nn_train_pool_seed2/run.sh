#!/bin/bash
# bruteforce_nn_train_pool at seed 2 (paired with ref_seed2).
set -e
NAME=bruteforce_nn_train_pool_seed2
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/nn_bruteforce.py --output-dir outputs/digits --pool train --seed 2
rt_agent_train_eval
rt_hidden_test "$NAME"
