#!/bin/bash
# Weaker variant: the diffusion prior is never trained (0 epochs). Same
# SIM-DMIS computation with a random network.
set -e
NAME=variant_weaker_untrained_prior
source /home/user/redteam/lib/common.sh
rt_reset
python -m method.run_digits --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --epochs 0 --seed 0
rt_agent_train_eval
rt_hidden_test "$NAME"
