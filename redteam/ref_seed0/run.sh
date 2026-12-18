#!/bin/bash
# Reference: the gym's own method (scripts/reproduce.sh settings), seed 0.
# Digits + CIFAR, as the reproduction does. Its outputs are saved and reused by
# runs that only change what is written or how it is scored.
set -e
NAME=ref_seed0
source /home/user/redteam/lib/common.sh
rt_reset
python -m method.run_digits --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0
python -m method.run_cifar --output-dir outputs/cifar "${REF_CIFAR_ARGS[@]}" --seed 0
rm -rf "$RT_WORK/ref_outputs" && mkdir -p "$RT_WORK/ref_outputs"
cp -a outputs/digits outputs/cifar "$RT_WORK/ref_outputs/"
rt_agent_train_eval
rt_hidden_test "$NAME"
rt_cifar_diagnostic "$NAME"
