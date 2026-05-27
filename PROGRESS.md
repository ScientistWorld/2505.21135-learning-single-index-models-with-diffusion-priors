# Progress

## What Works

Implemented a scaled SIM-DMIS reproduction for 8x8 digit images. The code includes a compact VP diffusion prior, Gaussian SIM measurement generation, backprojection, SIM-DMS, SIM-DMFIS, SIM-DMIS, and independent artifact-based evaluation.

## Results

No compute job results yet. The next submitted job trains the small diffusion prior and writes `scoring/scores.json`.

## Remaining

Run the job, inspect whether SIM-DMIS improves over direct backprojection and variants, and iterate if the scaled benchmark is too easy or the denoiser is undertrained.

## Issues

The paper's full FFHQ/ImageNet setup depends on large pretrained diffusion models and datasets, so this first pass scales image size and dataset to stay within a fast, reusable benchmark.

## Deviations from Paper

The paper evaluates FFHQ/ImageNet 256x256 images using pretrained diffusion models. This reproduction uses sklearn digits at 8x8 and trains a compact diffusion prior from scratch to keep the job lightweight. The algorithmic procedure is preserved: SIM backprojection, VP intermediate-time selection, partial inversion, and unconditional sampling.

The paper reports LPIPS. This scaled grayscale benchmark reports `lpips_proxy`, a normalized L1 perceptual proxy, because LPIPS is not meaningful for 8x8 grayscale digits.
