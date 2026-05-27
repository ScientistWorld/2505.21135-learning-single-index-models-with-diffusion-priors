#!/bin/bash
# Sweep SIM-DMIS CIFAR-10 scaling parameters under the corrected [0,1]
# measurement protocol. This is a compute-side job script: it assumes
# scripts/download.sh has already populated data/downloads on the login node.

set -e

cd /home/user

rm -rf outputs/cifar_sweep
rm -f scoring/cifar_sweep_*.json scoring/cifar_sweep_report_*.json
mkdir -p outputs/cifar_sweep scoring

COMMON_ARGS=(
  --test-count 8
  --batch-size 4
  --m 500
  --steps 50
  --inversion-steps 100
  --sampling-steps 50
  --seed 0
)

ONE_BIT_SCORES=()
for CS in 35 55 75; do
  for CP in 18 28 40 55 70; do
    OUT="outputs/cifar_sweep/one_bit_cs${CS}_cp${CP}"
    SCORE="scoring/cifar_sweep_one_bit_cs${CS}_cp${CP}.json"
    python -m method.run_cifar \
      --output-dir "$OUT" \
      "${COMMON_ARGS[@]}" \
      --measurements one_bit \
      --cs "$CS" \
      --one-bit-cs-prime "$CP"
    python -m eval.evaluate_outputs --output-dir "$OUT" --scores "$SCORE"
    ONE_BIT_SCORES+=("$SCORE")
  done
done

CUBIC_SCORES=()
for CS in 35 55 75; do
  for CP in 4 6 8 10 12 16; do
    OUT="outputs/cifar_sweep/cubic_cs${CS}_cp${CP}"
    SCORE="scoring/cifar_sweep_cubic_cs${CS}_cp${CP}.json"
    python -m method.run_cifar \
      --output-dir "$OUT" \
      "${COMMON_ARGS[@]}" \
      --measurements cubic \
      --cs "$CS" \
      --cubic-cs-prime "$CP"
    python -m eval.evaluate_outputs --output-dir "$OUT" --scores "$SCORE"
    CUBIC_SCORES+=("$SCORE")
  done
done

python -m eval.select_best_experiment \
  --base-scores scoring/scores.json \
  --output scoring/cifar_sweep_selected.json \
  --report scoring/cifar_sweep_report_one_bit.json \
  --experiment cifar10_one_bit \
  --method SIM-DMIS \
  --metric ssim \
  "${ONE_BIT_SCORES[@]}"

python -m eval.select_best_experiment \
  --base-scores scoring/cifar_sweep_selected.json \
  --output scoring/scores.json \
  --report scoring/cifar_sweep_report_cubic.json \
  --experiment cifar10_cubic \
  --method SIM-DMIS \
  --metric ssim \
  "${CUBIC_SCORES[@]}"

python validate.py --compare
