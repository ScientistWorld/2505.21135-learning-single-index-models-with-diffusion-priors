#!/bin/bash
# Reproduce the reference end to end (inside the compute container; data and
# weights must already be present from scripts/download.sh). No training is
# needed: the evaluator runs every solver in solvers/ on the visible split and
# on the hidden test split.

set -e
cd /home/user
bash scripts/evaluate_test.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
