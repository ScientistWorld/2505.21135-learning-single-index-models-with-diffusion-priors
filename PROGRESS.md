# Progress

## What Works

Implemented a scaled SIM-DMIS reproduction for 8x8 digit images. The code includes a compact VP diffusion prior, Gaussian SIM measurement generation, backprojection, SIM-DMS, SIM-DMFIS, SIM-DMIS, and independent artifact-based evaluation.

Added a closer CIFAR-10 path using the public `google/ddpm-cifar10-32` diffusion prior and the paper's CIFAR appendix measurement setting (`m=500`, 150 total NFEs for SIM-DMIS). Audit fixes removed compute-time downloads, renamed the L1 proxy metric honestly, switched inversion to a DM2M-style multistep update, and removed post-hoc norm matching from CIFAR diffusion outputs.

## Results

Job `1bf1faa8-997` completed successfully with the corrected 150-NFE default. On 32 held-out digit images with 1-bit measurements, SIM-DMIS reached PSNR 12.58 versus 8.12 for direct backprojection and 8.10 for full inversion. On cubic measurements, SIM-DMIS reached PSNR 12.41 versus 8.18 for backprojection and 8.16 for full inversion. SIM-DMS was close but slightly below SIM-DMIS in both settings.

The evaluator wrote `scoring/scores.json` and `python validate.py --compare` passed all scoring and structure checks. A follow-up audit removed unreported backprojection placeholders from `scoring/reference.json`; backprojection artifacts remain useful diagnostics, but the scored methods now all correspond to paper-reported table rows.

Job `403ceeef-b15` reran `scripts/evaluate.sh outputs/digits` inside the compute container after the audit fixes. It exited with code 0, rewrote `scoring/scores.json`, and `python validate.py --compare` again passed all scoring and import-separation checks.

Job `807dc547-de8` ran the audit-fixed digits and CIFAR-10 pipelines. CIFAR-10 1-bit SIM-DMIS reached PSNR 14.72 and SSIM 0.627 at 150 NFEs, above direct backprojection (PSNR 11.11, SSIM 0.017) and above the paper-reported QCS-SGM/DPS baselines for PSNR/SSIM at `m=500`. CIFAR-10 cubic SIM-DMIS reached only PSNR 7.26, below backprojection PSNR 11.11, so cubic scaling needs another iteration.

Job `24cfeb30-37d` reran CIFAR-10 with the cubic-link scaling correction. CIFAR-10 cubic SIM-DMIS improved to PSNR 12.19 and SSIM 0.556 at 150 NFEs. This beats direct backprojection and exceeds the paper's OneShot SSIM reference, but PSNR remains below the paper's OneShot PSNR value of 13.68.

## Remaining

The next submitted job will sweep cubic `C_s'` values on the CIFAR-10 pretrained-DDPM pipeline and select the best artifact-derived PSNR through evaluation code. Higher milestones beyond that would require making the CIFAR cubic setting support the claim on PSNR as well as SSIM, adding the reported CIFAR `m=1000` setting, or moving toward the paper's full FFHQ/ImageNet setup with larger pretrained diffusion models.

## Issues

The paper's full FFHQ/ImageNet setup depends on large pretrained diffusion models and datasets, so this reproduction scales part of the benchmark to digits and adds CIFAR-10 as a closer natural-image setting. The final run uses 100 inversion and 50 sampling steps for SIM-DMIS/SIM-DMFIS to match the paper's 150-NFE accounting.

The login-node Python environment does not have `torch`, so `scripts/evaluate.sh` cannot be rerun locally outside the container. Job `403ceeef-b15` confirmed the container setup has the required dependencies and can run the evaluator.

A continuation audit found that CIFAR targets were declared but not present in `scores.json`, and `scripts/run.sh` incorrectly called `scripts/download.sh` on compute nodes. CIFAR-10 data and DDPM weights are now present under `data/downloads/`, and compute scripts assume downloads have already been performed on the login node.

## Deviations from Paper

The paper evaluates FFHQ/ImageNet 256x256 images using pretrained diffusion models. This reproduction uses sklearn digits at 8x8 and trains a compact diffusion prior from scratch to keep the job lightweight. The algorithmic procedure is preserved: SIM backprojection, VP intermediate-time selection, partial inversion, and unconditional sampling.

The paper reports LPIPS. This environment reports `normalized_l1` as a lightweight proxy but does not compare it to paper LPIPS values; the comparable reproduced metrics are PSNR, SSIM, and NFE.
