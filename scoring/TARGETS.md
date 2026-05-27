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
