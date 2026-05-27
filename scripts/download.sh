#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.31 GB
# Estimated disk usage after extraction: 0.49 GB

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -s data/downloads/cifar-10/test_batch ]; then
  tmp="data/downloads/cifar-10-python.tar.gz"
  [ -s "$tmp" ] || curl -L --fail --retry 3 -o "$tmp" https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar -xzf "$tmp" -C data/downloads
  rm -rf data/downloads/cifar-10
  mv data/downloads/cifar-10-batches-py data/downloads/cifar-10
fi

mkdir -p data/downloads/ddpm-cifar10-32
for f in config.json scheduler_config.json model_index.json diffusion_pytorch_model.safetensors; do
  [ -s "data/downloads/ddpm-cifar10-32/$f" ] || \
    curl -L --fail --retry 3 -o "data/downloads/ddpm-cifar10-32/$f" \
      "https://huggingface.co/google/ddpm-cifar10-32/resolve/main/$f"
done
