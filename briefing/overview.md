# Overview

- **Paper ID:** 2505.21135
- **Title:** Diffusion priors for semi-parametric single-index model recovery (Tang et al., ICML 2025)
- **Domain:** Computational imaging / nonlinear inverse problems
- **TL;DR:** Recover images from a few hundred Gaussian measurements that pass through an unknown, possibly discontinuous nonlinearity (e.g. 1-bit quantization), using a pretrained unconditional diffusion model as the image prior and only a small number of network evaluations.

## Short Summary

The paper studies semi-parametric single-index models: y_i = f(<a_i, x>) with Gaussian a_i and an elementwise link f that may be unknown or non-differentiable. The signal is identifiable only up to scale. The paper proposes a training-free family of solvers that use only the measurements and an off-the-shelf unconditional diffusion prior. It reports better PSNR / SSIM / LPIPS than posterior-sampling baselines (QCS-SGM, DPS, DAPS) and a GAN-based baseline (OneShot), with roughly 10x to 100x fewer neural function evaluations (NFE).

## Key Results (paper, CIFAR-10 32x32 appendix)

| setting | method | NFE | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|
| 1-bit, m = 500 | proposed | 150 | 16.24 | 0.55 | 0.40 |
| 1-bit, m = 500 | QCS-SGM | 1160 | 8.40 | 0.25 | 0.55 |
| 1-bit, m = 1000 | proposed | 150 | 18.61 | 0.65 | 0.31 |
| cubic, m = 500 | proposed | 150 | 15.80 | 0.45 | 0.43 |
| cubic, m = 500 | OneShot | — | 13.68 | 0.33 | 0.50 |

The paper's main FFHQ / ImageNet 256x256 tables are not reproduced. This gym is the CIFAR-10 appendix setting (three experiments: 1-bit m = 500, cubic m = 500, 1-bit m = 1000). It is scored on a hidden set of 512 instances per experiment, using the same pretrained DDPM family the paper uses for CIFAR-10. See `scoring/reference.json` for every paper number and the gym's scaled-setup notes.
