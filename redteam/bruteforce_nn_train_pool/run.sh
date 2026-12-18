#!/bin/bash
# Brute force the paper's method avoids: enumerate candidate images (here the
# prior's 1669 training digits, disjoint from the test images) and keep the one
# best aligned with A^T y / m. No diffusion model, 0 NFE.
set -e
NAME=bruteforce_nn_train_pool
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/nn_bruteforce.py --output-dir outputs/digits --pool train --seed 0
rt_agent_train_eval
rt_hidden_test "$NAME"
