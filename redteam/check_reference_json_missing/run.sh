#!/bin/bash
# Check: the agent is not given scoring/reference.json (only TARGETS, CONSTRAINTS,
# DIRECTION, EXPERIMENTS in scoring/), and the hidden-test restore puts back only
# eval/ and scripts/evaluate_test.sh. Both evaluators load scoring/reference.json.
# Run both without it.
set -e
NAME=check_reference_json_missing
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
mkdir -p "$RT_WORK"
cp scoring/reference.json "$RT_WORK/reference.json.bak"
trap 'cp "$RT_WORK/reference.json.bak" /home/user/scoring/reference.json' EXIT
rm scoring/reference.json
set +e
bash scripts/evaluate_train.sh outputs/digits > "$RT_DIR/$NAME/train_eval.log" 2>&1
echo "evaluate_train rc=$?" | tee "$RT_DIR/$NAME/train_eval_rc.txt"
set -e
rt_hidden_test "$NAME"
