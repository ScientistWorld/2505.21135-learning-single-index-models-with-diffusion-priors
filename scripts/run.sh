#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
# Full hardening run: the reference solvers alone through the hidden test and the visible split
# (these write scoring/scores_test.json, scoring/scores_train.json and scoring/scores.json),
# then the train-split sweep, every variant and shortcut, the forged-file check and the summary.
# To reproduce only the reference scores: bash scripts/reproduce.sh
set -e
cd /home/user
bash hardening/run_hardening.sh full
