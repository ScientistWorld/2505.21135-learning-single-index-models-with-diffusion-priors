# Problem Definition

## Research Question

Recover a high-dimensional image signal from a small number of Gaussian nonlinear measurements when the elementwise nonlinear link function is unknown or difficult to use. The signal is identifiable only up to scale, so recovery is evaluated on normalized images under fixed measurement models.

## Why It Matters

Many imaging systems produce quantized, saturated, or otherwise nonlinear measurements. A good solver should reconstruct plausible images without requiring a differentiable or known sensor nonlinearity.

## Success Criteria

A successful solution produces reconstructions with high PSNR and SSIM, low perceptual error, and low neural function evaluation count under fixed measurement budgets for 1-bit and cubic nonlinear observations.
