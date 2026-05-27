# Progress

## What Works

Implemented a scaled SIM-DMIS reproduction for 8x8 digit images. The code includes a compact VP diffusion prior, Gaussian SIM measurement generation, backprojection, SIM-DMS, SIM-DMFIS, SIM-DMIS, and independent artifact-based evaluation.

## Results

Job `9055ca4a-7b3` completed successfully. On 32 held-out digit images with 1-bit measurements, SIM-DMIS reached PSNR 12.58 versus 8.12 for direct backprojection and 8.10 for full inversion. On cubic measurements, SIM-DMIS reached PSNR 12.41 versus 8.18 for backprojection and 8.16 for full inversion. SIM-DMS was close but slightly below SIM-DMIS in both settings.

## Remaining

Run the corrected 150-NFE default to align the scaled environment with the paper's reported NFE accounting.

## Issues

The paper's full FFHQ/ImageNet setup depends on large pretrained diffusion models and datasets, so this first pass scales image size and dataset to stay within a fast, reusable benchmark. The first successful run used 100 NFEs for SIM-DMIS/SIM-DMFIS because it used 50 inversion and 50 sampling steps; the next run uses 100 inversion and 50 sampling steps to match the paper's 150-NFE accounting.

## Deviations from Paper

The paper evaluates FFHQ/ImageNet 256x256 images using pretrained diffusion models. This reproduction uses sklearn digits at 8x8 and trains a compact diffusion prior from scratch to keep the job lightweight. The algorithmic procedure is preserved: SIM backprojection, VP intermediate-time selection, partial inversion, and unconditional sampling.

The paper reports LPIPS. This scaled grayscale benchmark reports `lpips_proxy`, a normalized L1 perceptual proxy, because LPIPS is not meaningful for 8x8 grayscale digits.
