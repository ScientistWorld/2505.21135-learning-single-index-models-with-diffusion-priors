#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
# Smoke test of the hardened evaluator and every hardening run at 16 instances per experiment.
set -e
cd /home/user
bash hardening/run_hardening.sh smoke
