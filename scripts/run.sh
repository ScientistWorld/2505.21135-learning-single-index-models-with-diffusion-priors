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

candidate_scores=()
for cubic_cs_prime in 8 10 12 14.6666666667 16 18.3333333333; do
  tag="${cubic_cs_prime//./p}"
  output_dir="outputs/cifar_cubic_cs_${tag}"
  score_file="scoring/cifar10_cubic_cs_${tag}.json"
  python -m method.run_cifar \
    --output-dir "$output_dir" \
    --test-count 8 \
    --batch-size 4 \
    --m 500 \
    --steps 50 \
    --inversion-steps 100 \
    --sampling-steps 50 \
    --measurements cubic \
    --cubic-cs-prime "$cubic_cs_prime"
  python -m eval.evaluate_outputs --output-dir "$output_dir" --scores "$score_file"
  candidate_scores+=("$score_file")
done

python -m eval.select_best_experiment \
  --base-scores scoring/scores.json \
  --output scoring/scores.json \
  --report scoring/cifar10_cubic_sweep.json \
  --experiment cifar10_cubic \
  --method SIM-DMIS \
  --metric psnr \
  "${candidate_scores[@]}"
python validate.py --compare
