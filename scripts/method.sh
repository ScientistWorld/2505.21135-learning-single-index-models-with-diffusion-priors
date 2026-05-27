#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="outputs/digits"
PREV=""
for ARG in "$@"; do
  if [ "$PREV" = "--output-dir" ]; then
    OUTPUT_DIR="$ARG"
    break
  fi
  case "$ARG" in
    --output-dir=*)
      OUTPUT_DIR="${ARG#--output-dir=}"
      break
      ;;
  esac
  PREV="$ARG"
done

python -m method.run_digits "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR"
