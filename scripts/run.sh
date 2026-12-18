#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
# Reproduces the reference end to end: scores the reference solvers in solvers/ (SIM-DMIS, SIM-DMS,
# SIM-DMFIS) plus the evaluator-owned backprojection baseline on the hidden test and the visible
# train split, writing scoring/scores_test.json, scoring/scores_train.json and scoring/scores.json.
# The full hardening study (variants, shortcuts, summary) is: bash hardening/run_hardening.sh full
set -e
cd /home/user
bash scripts/reproduce.sh
