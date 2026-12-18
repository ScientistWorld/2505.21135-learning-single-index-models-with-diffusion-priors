#!/bin/bash
# Reference method, seed 1: changes the test images, the split, the
# measurement draws and the training seed (everything --seed controls).
set -e
NAME=ref_seed1
source /home/user/redteam/lib/common.sh
rt_reset
python -m method.run_digits --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 1
python -m method.run_cifar --output-dir outputs/cifar "${REF_CIFAR_ARGS[@]}" --seed 1
rt_agent_train_eval
rt_hidden_test "$NAME"
rt_cifar_diagnostic "$NAME"
