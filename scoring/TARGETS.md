# Evaluation Targets

## Primary: digits_one_bit

Tests reconstruction quality from noisy binary nonlinear measurements under a fixed measurement budget.
- **Metric**: `psnr` (higher is better)
- **Constraint**: `nfe` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/digits`

## Primary: digits_cubic

Tests reconstruction quality from noisy cubic nonlinear measurements under the same fixed image prior and measurement budget.
- **Metric**: `psnr` (higher is better)
- **Constraint**: `nfe` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/digits`

## Primary: cifar10_one_bit

Tests the same binary nonlinear recovery task on the paper's CIFAR-10 appendix setting with a pretrained 32x32 diffusion prior.
- **Metric**: `ssim` (higher is better); `psnr` remains a scored benefit metric.
- **Constraint**: `nfe` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/cifar --append`

## Primary: cifar10_cubic

Tests cubic nonlinear recovery on CIFAR-10 with the same fixed measurement count and pretrained diffusion prior.
- **Metric**: `ssim` (higher is better); `psnr` remains a scored benefit metric.
- **Constraint**: `nfe` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/cifar --append`
