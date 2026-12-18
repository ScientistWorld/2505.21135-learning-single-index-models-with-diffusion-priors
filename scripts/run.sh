#!/bin/bash
# TEMPORARY (red-team audit): run all redteam/<name>/run.sh in one job.
# Restored to the gym's version with git at the end of the audit.
set -e
cd /home/user
bash redteam/run_all.sh
