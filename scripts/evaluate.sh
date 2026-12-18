#!/bin/bash
# Standard evaluation entry point: scores every solver in solvers/ on the
# visible split and writes scoring/scores.json (same numbers as
# scripts/evaluate_train.sh). Uses only code in eval/ and never imports method/.
#
# Usage: bash scripts/evaluate.sh

set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate --scores scoring/scores.json
