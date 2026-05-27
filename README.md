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
- The scaled reproduction keeps the same computational protocol on bundled 8x8 digit images.

---

# Problem Definition

## Research Question

Recover a high-dimensional image signal from a small number of Gaussian nonlinear measurements when the elementwise nonlinear link function is unknown or difficult to use. The signal is identifiable only up to scale, so recovery is evaluated on normalized images under fixed measurement models.

## Why It Matters

Many imaging systems produce quantized, saturated, or otherwise nonlinear measurements. A good solver should reconstruct plausible images without requiring a differentiable or known sensor nonlinearity.

## Success Criteria

A successful solution produces reconstructions with high PSNR and SSIM, low perceptual error, and low neural function evaluation count under fixed measurement budgets for 1-bit and cubic nonlinear observations.

---

# Paper's Method

## Key Contribution

The paper proposes SIM-DMIS, a diffusion-prior reconstruction method for semi-parametric single-index measurements with unknown nonlinear links.

## Approach

The method first computes the Gaussian backprojection `A^T y / m`, which is treated as a noisy version of the normalized target signal. It chooses an intermediate diffusion time `t*` by matching the VP schedule noise ratio `sigma_t / alpha_t = C_s / sqrt(m)`. The scaled backprojection is then partially inverted from `t*` to the terminal diffusion time and sampled back to the data endpoint with the unconditional diffusion prior.

The reproduction implements this computation directly: VP schedule, learned `x0` predictor, DDIM-style sampling, numerical inversion, SIM-DMIS, and the SIM-DMS/SIM-DMFIS variants.

## Main Claims

The primary claim is that partial inversion followed by unconditional sampling reconstructs nonlinear SIM measurements better than direct backprojection and full inversion, while using far fewer neural function evaluations than posterior-sampling baselines. Secondary claims include robustness across 1-bit and cubic nonlinear links.

---

# Evaluation

## Metrics

Reconstructions are compared against held-out target images. PSNR and SSIM are higher-is-better image fidelity metrics. The scaled benchmark uses a normalized L1 perceptual proxy named `lpips_proxy`, lower is better, because LPIPS is not meaningful for 8x8 grayscale digits. `nfe` records the number of neural function evaluations and is a constraint metric: lower is better for comparable fidelity.

## Baselines and Targets

The benchmark scores a direct Gaussian backprojection baseline and three solver variants with different compute/fidelity tradeoffs. The paper's reported FFHQ 1-bit and cubic numbers are stored in `scoring/reference.json`; the reproduced environment uses a smaller bundled digits dataset to make the same protocol inexpensive.

## Evaluation Protocol

Run the method to write target images and reconstructions under `outputs/digits`, then run `scripts/evaluate.sh outputs/digits`. The evaluator reads those artifacts and writes `scoring/scores.json`. The default setting uses fixed seeds, noisy 1-bit and cubic measurements with Gaussian noise standard deviation 0.05, and a measurement ratio of 0.5 on 8x8 images.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 00:00] - none
- Read the paper and identified SIM-DMIS as the core algorithm.
- Implemented scaled method/evaluation code and prepared the first compute job.

### [2026-05-27 16:55] - core_claim
- Job `9055ca4a-7b3` ran the SIM-DMIS pipeline end to end on 1-bit and cubic nonlinear measurements.
- SIM-DMIS improved substantially over direct backprojection and full inversion on both scaled experiments.

### [2026-05-27 16:58] - core_claim
- Job `1bf1faa8-997` reran the pipeline with corrected 150-NFE accounting.
- `python validate.py --compare` passed, and final scores are written in `scoring/scores.json`.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
