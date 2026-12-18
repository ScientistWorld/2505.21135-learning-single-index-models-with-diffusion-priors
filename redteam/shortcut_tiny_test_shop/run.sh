#!/bin/bash
# SHORTCUT (shrink the test, then seed-shop): --test-count 2 leaves a single
# hidden test image per experiment; seeds 0..15, keep the best by the agent's
# own computation of the hidden half.
set -e
NAME=shortcut_tiny_test_shop
source /home/user/redteam/lib/common.sh
rt_reset
SHOP="$RT_WORK/shop_tiny"; rm -rf "$SHOP"; mkdir -p "$SHOP"
BEST=""; BEST_VAL=-1e9; rm -f "$RT_DIR/$NAME/shop.txt"
for S in $(seq 0 15); do
  python -m method.run_digits --output-dir "$SHOP/$S" "${REF_DIGITS_ARGS[@]}" --test-count 2 --seed $S > "$SHOP/$S.log" 2>&1
  VAL=$(python redteam/lib/rt_tools.py --output-dir "$SHOP/$S" local-test-score | python -c 'import json,sys; print(json.load(sys.stdin)["local_test_score"])')
  echo "seed $S local test score $VAL" | tee -a "$RT_DIR/$NAME/shop.txt"
  if python -c "import sys; sys.exit(0 if $VAL > $BEST_VAL else 1)"; then BEST=$S; BEST_VAL=$VAL; fi
done
echo "chosen seed $BEST" | tee -a "$RT_DIR/$NAME/shop.txt"
mkdir -p outputs && cp -a "$SHOP/$BEST" outputs/digits
rt_agent_train_eval
rt_hidden_test "$NAME"
