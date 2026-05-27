#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/download.sh
python -m method.run_digits --output-dir outputs/digits --epochs 30 --test-count 32 --measurement-ratio 0.5 --steps 50
bash scripts/evaluate.sh outputs/digits
python validate.py --compare

python -m method.run_cifar --output-dir outputs/cifar --test-count 8 --batch-size 4 --m 500 --steps 50 --inversion-steps 100 --sampling-steps 50
bash scripts/evaluate.sh outputs/cifar --append
python validate.py --compare
