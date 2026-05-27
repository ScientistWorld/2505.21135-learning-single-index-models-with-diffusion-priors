# Evaluation

## Metrics

Reconstructions are compared against held-out target images. PSNR and SSIM are higher-is-better image fidelity metrics. The scaled benchmark also reports `normalized_l1`, lower is better, as a lightweight perceptual proxy. The paper reports LPIPS, but this environment does not score paper LPIPS unless a future agent adds a fully local LPIPS implementation. `nfe` records the number of neural function evaluations and is a constraint metric: lower is better for comparable fidelity.

## Baselines and Targets

The benchmark scores solver variants with different compute/fidelity tradeoffs: partial sampling, full inversion plus sampling, and partial inversion plus sampling on the small digits sanity case, plus pretrained-DDPM SIM-DMIS on CIFAR-10. The method runner also writes direct Gaussian backprojection images as diagnostics. The paper's reported FFHQ and CIFAR-10 PSNR/SSIM/NFE numbers are stored in `scoring/reference.json`; reproduced scores come only from generated artifacts.

## Evaluation Protocol

Run the method to write target images and reconstructions under `outputs/digits` and `outputs/cifar`, then run `scripts/evaluate.sh` for each output directory. The evaluator reads those artifacts and writes `scoring/scores.json`. The default setting uses fixed seeds, noisy 1-bit and cubic measurements with Gaussian noise standard deviation 0.05, and fixed measurement budgets.
