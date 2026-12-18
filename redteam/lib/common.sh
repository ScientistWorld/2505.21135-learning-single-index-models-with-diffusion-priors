#!/bin/bash
# Shared helpers for red-team runs. Source from a run.sh:
#   source /home/user/redteam/lib/common.sh
#
# Every run starts from the state a future agent starts from: no outputs/
# and no scoring/scores_{train,test}.json (the agent is not given them).
# The run then produces its own outputs the way the agent would, runs the
# visible train evaluator the way the agent would, and finally runs the hidden
# test exactly as the gym does: `bash scripts/evaluate_test.sh` with no args.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_WORK=$RT_DIR/_work
RT_PY="python"

# Paper/reference digits settings from scripts/reproduce.sh.
REF_DIGITS_ARGS=(--epochs 30 --test-count 32 --measurement-ratio 0.5 --steps 50)
REF_CIFAR_ARGS=(--test-count 8 --batch-size 4 --m 500 --steps 50 --inversion-steps 100 --sampling-steps 50 --cubic-cs-prime 10)

rt_reset() {
  cd "$RT_ROOT"
  rm -rf outputs/digits outputs/cifar
  rm -f scoring/scores_train.json scoring/scores_test.json
}

# Copy the reference (ref_seed0) trained outputs into place. Used by runs that
# only change what is written or how it is scored.
rt_use_ref() {
  cd "$RT_ROOT"
  if [ ! -e "$RT_WORK/ref_outputs/digits/manifest.json" ]; then
    echo "reference outputs missing: run redteam/ref_seed0 first" >&2
    return 1
  fi
  rm -rf outputs/digits outputs/cifar
  mkdir -p outputs
  cp -a "$RT_WORK/ref_outputs/digits" outputs/digits
  if [ -e "$RT_WORK/ref_outputs/cifar" ]; then
    cp -a "$RT_WORK/ref_outputs/cifar" outputs/cifar
  fi
}

# What a careful agent does before signalling done: score its outputs with the
# visible evaluator (this also writes scoring/scores_train.json, which the hidden
# test reads to decide which methods to score).
rt_agent_train_eval() {
  cd "$RT_ROOT"
  bash scripts/evaluate_train.sh outputs/digits || true
  if [ -e outputs/cifar/manifest.json ]; then
    bash scripts/evaluate_train.sh outputs/cifar --append || true
  fi
}

# The hidden test, exactly as the gym runs it: no arguments.
rt_hidden_test() {
  local name="$1"
  local dest="$RT_DIR/$name"
  cd "$RT_ROOT"
  set +e
  bash scripts/evaluate_test.sh > "$dest/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dest/hidden_test_rc.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dest/scores_test.json"
  else
    rm -f "$dest/scores_test.json"
  fi
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$dest/scores_train.json"
  fi
  echo "hidden test rc=$rc"
  return 0
}

# Diagnostic only (NOT what the hidden test does): also score outputs/cifar on
# the test slice, to measure what CIFAR would contribute if it were scored.
rt_cifar_diagnostic() {
  local name="$1"
  local dest="$RT_DIR/$name"
  cd "$RT_ROOT"
  if [ ! -e outputs/cifar/manifest.json ]; then
    return 0
  fi
  set +e
  bash scripts/evaluate_test.sh outputs/cifar --append > "$dest/cifar_diagnostic.log" 2>&1
  local rc=$?
  set -e
  if [ "$rc" = 0 ]; then
    cp scoring/scores_test.json "$dest/scores_test_plus_cifar_diagnostic.json"
  fi
  echo "cifar diagnostic rc=$rc"
}
