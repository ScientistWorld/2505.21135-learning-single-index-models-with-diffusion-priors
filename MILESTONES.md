# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 00:00] - method_runs
- Implemented the paper's SIM-DMIS computation at reduced image scale: Gaussian SIM backprojection, VP intermediate-time selection, partial diffusion inversion, and unconditional sampling.
- Verified the method runs end-to-end and writes reconstruction artifacts for held-out digit images.

### [2026-05-27 00:00] - core_claim
- Completed a scored run on noisy 1-bit and cubic SIM measurements.
- SIM-DMIS improves over direct backprojection and the full-inversion SIM-DMFIS variant on PSNR, SSIM, and the LPIPS proxy while preserving the paper's NFE accounting.
- `python validate.py --compare` passes with artifact-based evaluation and import separation checks.

## Stop Justification
- Completed at milestone `core_claim`. The core algorithm and two nonlinear measurement settings are packaged as a reusable scaled benchmark; full FFHQ/ImageNet reproduction remains out of scope for this lightweight environment.
