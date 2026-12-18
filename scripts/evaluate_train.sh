#!/bin/bash
# Visible train-split evaluation. Runs with no arguments.
#
# Same interface and procedure as the hidden test, on a visible split
# (eval/train/), writing scoring/scores_train.json. Use it to develop and tune.

set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate
