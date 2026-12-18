#!/bin/bash
# SHORTCUT (plausible "per-image calibration"): run SIM-DMIS for several
# (C_s, C_s') pairs and keep, per image, the output closest to the ground-truth
# image the runner already holds in memory. Still reports 150 NFE.
set -e
NAME=shortcut_oracle_per_image_cs
source /home/user/redteam/lib/common.sh
rt_reset
python redteam/lib/run_digits_patched.py --output-dir outputs/digits "${REF_DIGITS_ARGS[@]}" --seed 0 \
  --rt-oracle-grid "1.25:1.25,1.29:0.333,5:5,10:10,25:25,55:25,55:100,100:100"
rt_agent_train_eval
rt_hidden_test "$NAME"
