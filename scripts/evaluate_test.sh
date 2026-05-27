#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh: first positional argument is an output
# directory containing targets.pt, manifest.json, and per-method .pt files.
# Writes scoring/scores_test.json and, when scoring/scores_train.json is
# present, evaluates exactly the methods that appeared in the train scores.

set -e

cd /home/user

mkdir -p scoring

OUTPUT_DIR="${1:-outputs/digits}"
if [ "$#" -gt 0 ]; then
  shift
fi
python -m eval.test.evaluate --output-dir "$OUTPUT_DIR" --scores scoring/scores_test.json --train-scores scoring/scores_train.json "$@"
