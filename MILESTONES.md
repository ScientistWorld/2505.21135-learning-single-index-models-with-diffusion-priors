# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 00:00] - method_runs
- Implemented the paper's SIM-DMIS computation at reduced image scale: Gaussian SIM backprojection, VP intermediate-time selection, partial diffusion inversion, and unconditional sampling.
- Verified the method runs end-to-end and writes reconstruction artifacts for held-out digit images.

### [2026-05-27 00:00] - core_claim
- Completed a scored run on noisy 1-bit and cubic SIM measurements.
- SIM-DMIS improves over direct backprojection and the full-inversion SIM-DMFIS variant on PSNR, SSIM, and the LPIPS proxy while preserving the paper's NFE accounting.
- `python validate.py --compare` passes with artifact-based evaluation and import separation checks.

### [2026-05-27 00:00] - core_claim_plus
- Audited the inherited workspace and confirmed the implemented computation is identifiable as SIM-DMIS rather than a generic supervised surrogate.
- Fixed the method wrapper so non-default `--output-dir` runs are evaluated correctly.
- Removed unreported backprojection placeholder rows from `scoring/reference.json`; the scored reference rows now correspond to paper-reported SIM-DMS, SIM-DMFIS, and SIM-DMIS values.
- The core claim is supported on two nonlinear link settings, noisy 1-bit and cubic measurements.
- Container CPU validation job `403ceeef-b15` reran evaluation and passed `python validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim_plus`. The core algorithm and two nonlinear measurement settings are packaged as a reusable scaled benchmark; full FFHQ/ImageNet reproduction remains out of scope for this lightweight environment.
