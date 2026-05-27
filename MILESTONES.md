# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 17:05] - core_claim
- Fixed reduced benchmark fidelity issues by training the digits prior in the same unit-sphere representation used for SIM measurements and by passing the raw SIM backprojection into the paper method.
- Added a pending CIFAR-10 pretrained-DDPM reproduction path for the paper's appendix setting; awaiting compute validation before claiming a higher milestone.

### [2026-05-27 17:32] - core_claim
- Audited the continued workspace and found the CIFAR targets were unscored, compute scripts still attempted downloads, and the L1 proxy metric was mislabeled against paper LPIPS.
- Fixed the submission path so downloads are performed before jobs, made evaluation errors explicit, renamed the proxy metric to `normalized_l1`, switched inversion to a DM2M-style multistep update, and prepared a compute job to regenerate digits scores and append CIFAR scores.

### [2026-05-27 17:58] - core_claim_plus
- Job `807dc547-de8` completed successfully and produced CIFAR-10 outputs in addition to the digits reproduction.
- CIFAR-10 1-bit SIM-DMIS reached PSNR 14.72 and SSIM 0.627 with 150 NFEs, outperforming direct backprojection and the paper-reported baseline PSNR/SSIM values for QCS-SGM, DPS-N, and DPS-L at the same measurement count.
- CIFAR-10 cubic SIM-DMIS underperformed backprojection, so the next job tunes only the cubic scaling parameter while preserving the SIM-DMIS algorithm.

## Stop Justification
- Not stopping; submitting another job to improve the failed CIFAR-10 cubic setting.
