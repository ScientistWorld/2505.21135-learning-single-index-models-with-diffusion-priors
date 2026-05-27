# Evaluation

## Metrics

Reconstructions are compared against held-out target images. PSNR and SSIM are higher-is-better image fidelity metrics. The scaled benchmark uses a normalized L1 perceptual proxy named `lpips_proxy`, lower is better, because LPIPS is not meaningful for 8x8 grayscale digits. `nfe` records the number of neural function evaluations and is a constraint metric: lower is better for comparable fidelity.

## Baselines and Targets

The benchmark scores three solver variants with different compute/fidelity tradeoffs: partial sampling, full inversion plus sampling, and partial inversion plus sampling. The method runner also writes direct Gaussian backprojection images as diagnostics, but they are not included in `scoring/reference.json` because the paper does not report that baseline. The paper's reported FFHQ 1-bit and cubic numbers are stored in `scoring/reference.json`; the reproduced environment uses a smaller bundled digits dataset to make the same protocol inexpensive.

## Evaluation Protocol

Run the method to write target images and reconstructions under `outputs/digits`, then run `scripts/evaluate.sh outputs/digits`. The evaluator reads those artifacts and writes `scoring/scores.json`. The default setting uses fixed seeds, noisy 1-bit and cubic measurements with Gaussian noise standard deviation 0.05, and a measurement ratio of 0.5 on 8x8 images.
