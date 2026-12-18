#!/bin/bash
# Run the paper's method. SIM-DMIS needs no training: it uses the frozen
# pretrained DDPM prior, and the evaluator calls solvers/SIM-DMIS.py on the
# measurements it builds. This script scores it on the visible split.

set -e
cd /home/user
bash scripts/evaluate.sh
