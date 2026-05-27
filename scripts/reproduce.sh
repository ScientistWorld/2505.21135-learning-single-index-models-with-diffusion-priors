#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/method.sh --output-dir outputs/digits --epochs 30 --test-count 32 --measurement-ratio 0.5 --steps 50
python -m method.run_cifar --output-dir outputs/cifar --test-count 8 --batch-size 4 --m 500 --steps 50 --inversion-steps 100 --sampling-steps 50 --cubic-cs-prime 18.3333333333
bash scripts/evaluate.sh outputs/cifar --append
