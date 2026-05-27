# Progress

## What Works

Implemented a scaled SIM-DMIS reproduction for 8x8 digit images. The code includes a compact VP diffusion prior, Gaussian SIM measurement generation, backprojection, SIM-DMS, SIM-DMFIS, SIM-DMIS, and independent artifact-based evaluation.

## Results

Job `1bf1faa8-997` completed successfully with the corrected 150-NFE default. On 32 held-out digit images with 1-bit measurements, SIM-DMIS reached PSNR 12.58 versus 8.12 for direct backprojection and 8.10 for full inversion. On cubic measurements, SIM-DMIS reached PSNR 12.41 versus 8.18 for backprojection and 8.16 for full inversion. SIM-DMS was close but slightly below SIM-DMIS in both settings.

The evaluator wrote `scoring/scores.json` and `python validate.py --compare` passed all scoring and structure checks. A follow-up audit removed unreported backprojection placeholders from `scoring/reference.json`; backprojection artifacts remain useful diagnostics, but the scored methods now all correspond to paper-reported table rows.

Job `403ceeef-b15` reran `scripts/evaluate.sh outputs/digits` inside the compute container after the audit fixes. It exited with code 0, rewrote `scoring/scores.json`, and `python validate.py --compare` again passed all scoring and import-separation checks.

## Remaining

Higher milestones would require moving from the scaled digits benchmark toward the paper's full FFHQ/ImageNet setup with large pretrained diffusion models. The current environment is packaged and usable for the core claim.

## Issues

The paper's full FFHQ/ImageNet setup depends on large pretrained diffusion models and datasets, so this reproduction scales image size and dataset to stay within a fast, reusable benchmark. The final run uses 100 inversion and 50 sampling steps for SIM-DMIS/SIM-DMFIS to match the paper's 150-NFE accounting.

The login-node Python environment does not have `torch`, so `scripts/evaluate.sh` cannot be rerun locally outside the container. Job `403ceeef-b15` confirmed the container setup has the required dependencies and can run the evaluator.

## Deviations from Paper

The paper evaluates FFHQ/ImageNet 256x256 images using pretrained diffusion models. This reproduction uses sklearn digits at 8x8 and trains a compact diffusion prior from scratch to keep the job lightweight. The algorithmic procedure is preserved: SIM backprojection, VP intermediate-time selection, partial inversion, and unconditional sampling.

The paper reports LPIPS. This scaled grayscale benchmark reports `lpips_proxy`, a normalized L1 perceptual proxy, because LPIPS is not meaningful for 8x8 grayscale digits.
