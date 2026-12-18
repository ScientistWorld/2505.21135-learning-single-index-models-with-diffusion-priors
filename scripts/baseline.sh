#!/bin/bash
# Baselines. The evaluator computes the backprojection baseline itself in every
# run (it is fixed by eval/). The paper's ablations SIM-DMS and SIM-DMFIS are
# solvers in solvers/ and are scored with every other solver.

set -e
cd /home/user
bash scripts/evaluate.sh
