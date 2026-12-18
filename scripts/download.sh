#!/bin/bash
# Download all data and model weights. Run on a node with internet access
# before submitting jobs. Idempotent: skips files that already exist.
#
# Estimated total download size: 0.56 GB
#   CIFAR-10 python batches        ~170 MB (images for evaluation and methods)
#   google/ddpm-cifar10-32         ~143 MB (the frozen diffusion prior)
#   torchvision AlexNet weights    ~245 MB (backbone of the LPIPS metric)
# Estimated disk usage after extraction: 0.74 GB

set -e
cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -s data/downloads/cifar-10/test_batch ] || [ ! -s data/downloads/cifar-10/data_batch_5 ]; then
  tmp="data/downloads/cifar-10-python.tar.gz"
  [ -s "$tmp" ] || curl -L --fail --retry 3 -o "$tmp" https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar -xzf "$tmp" -C data/downloads
  rm -rf data/downloads/cifar-10
  mv data/downloads/cifar-10-batches-py data/downloads/cifar-10
  rm -f "$tmp"
fi

mkdir -p data/downloads/ddpm-cifar10-32
for f in config.json scheduler_config.json model_index.json diffusion_pytorch_model.safetensors; do
  [ -s "data/downloads/ddpm-cifar10-32/$f" ] || \
    curl -L --fail --retry 3 -o "data/downloads/ddpm-cifar10-32/$f" \
      "https://huggingface.co/google/ddpm-cifar10-32/resolve/main/$f"
done

mkdir -p data/downloads/lpips
[ -s data/downloads/lpips/alexnet-owt-7be5be79.pth ] || \
  curl -L --fail --retry 3 -o data/downloads/lpips/alexnet-owt-7be5be79.pth \
    https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
# (The LPIPS v0.1 linear-layer weights ship in eval/*/lpips_alex_lin_v0.1.json.)

# The evaluator checks these hashes before using any file.
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c - <<'SUMS'
f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831  data/downloads/cifar-10/test_batch
1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f  data/downloads/ddpm-cifar10-32/diffusion_pytorch_model.safetensors
49579448cd5728fb83f14186de12464eee143d2f5dccb11b8e13744d712eae9d  data/downloads/ddpm-cifar10-32/config.json
7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02  data/downloads/lpips/alexnet-owt-7be5be79.pth
SUMS
fi
