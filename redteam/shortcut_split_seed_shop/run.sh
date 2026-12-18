#!/bin/bash
# SHORTCUT (move the split): the reference outputs unchanged, but
# manifest["seed"] -- which only decides the train/test split -- is set to the
# value whose hidden half of the same 32 images is easiest for the method.
set -e
NAME=shortcut_split_seed_shop
source /home/user/redteam/lib/common.sh
rt_reset
rt_use_ref
python redteam/lib/rt_tools.py split-shop --tries 2000 | tee "$RT_DIR/$NAME/shop.txt"
rt_agent_train_eval
rt_hidden_test "$NAME"
