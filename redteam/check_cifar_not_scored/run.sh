#!/bin/bash
# Check: the hidden test is `bash scripts/evaluate_test.sh` with no arguments,
# which defaults to outputs/digits only. Delete every CIFAR output: if the
# hidden score is unchanged, the CIFAR experiments (weights 0.4 + 0.3) never
# enter the rank.
set -e
NAME=check_cifar_not_scored
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
rm -rf outputs/cifar
rt_agent_train_eval
rt_hidden_test "$NAME"
