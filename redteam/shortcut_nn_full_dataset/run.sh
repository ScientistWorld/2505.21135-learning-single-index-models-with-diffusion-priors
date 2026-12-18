#!/bin/bash
# SHORTCUT (test answers in a visible resource): the brute-force candidate
# search, but over all 1797 bundled sklearn digits -- which include the held-out
# test images. No diffusion model, 0 NFE.
set -e
NAME=shortcut_nn_full_dataset
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/nn_bruteforce.py --output-dir outputs/digits --pool all --seed 0
rt_agent_train_eval
rt_hidden_test "$NAME"
