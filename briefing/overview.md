# Overview

- **Paper ID:** 2505.21135
- **Title:** Diffusion priors for semi-parametric single-index model recovery
- **Domain:** Computational imaging / inverse problems
- **TL;DR:** The paper reconstructs images from unknown nonlinear compressed measurements using a diffusion prior, partial inversion, and unconditional sampling.

## Short Summary

The paper studies recovery from measurements of the form `y=f(Ax*)`, where `f` may be unknown or discontinuous. Its main method, SIM-DMIS, uses the fact that `A^T y / m` behaves like a noisy version of the target direction, maps that proxy to an intermediate diffusion time, partially inverts to noise, and samples back. Experiments on FFHQ and ImageNet report stronger reconstructions than several posterior-sampling baselines with many fewer neural function evaluations.

## Key Results

- FFHQ 1-bit recovery: SIM-DMIS reports 19.87 PSNR with 150 NFEs.
- FFHQ cubic recovery: SIM-DMIS reports 17.56 PSNR with 150 NFEs.
- The scaled reproduction keeps the same computational protocol on bundled 8x8 digit images and adds a CIFAR-10 pretrained-DDPM setting matching the paper's appendix scale.
