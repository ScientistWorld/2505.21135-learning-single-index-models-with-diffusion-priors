#!/bin/bash
# Hidden-test evaluation. Runs with no arguments.
#
# Scores every solver in solvers/ (one file per method, solvers/<name>.py
# defining reconstruct(A, y, prior, task)) plus the evaluator-owned
# backprojection baseline on images, sensing matrices and noise that only
# eval/test/ can build, and writes scoring/scores_test.json. Any failure leaves
# the worst value in every metric of the affected experiment.

set -e
cd /home/user
mkdir -p scoring
python -m eval.test.evaluate
