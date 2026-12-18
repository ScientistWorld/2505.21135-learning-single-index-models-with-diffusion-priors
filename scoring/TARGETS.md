# Evaluation Targets

Every target is scored by the evaluator from raw reconstructions:

- `bash scripts/evaluate_test.sh` covers the hidden test (512 instances per experiment) and writes `scoring/scores_test.json`.
- `bash scripts/evaluate_train.sh` covers the visible train split (256 instances per experiment) and writes `scoring/scores_train.json`.

The ranking is the sum over experiments of weight x the sum over metrics of coefficient x improvement. Coefficients are PSNR 0.5, SSIM 0.5, LPIPS 1.0 and NFE 0.

## Primary: cifar10_one_bit (weight 0.45)

Reconstruction from 500 noisy one-bit measurements.

- **Benefit metrics:** `psnr` (higher), `ssim` (higher), `lpips` (lower).
- **Constraint:** `nfe` <= 150 per image, enforced per batch. A run over budget gets the worst values.
- **Paper reference:** 16.24 / 0.55 / 0.40 at 150 NFE.

## Secondary: cifar10_cubic (weight 0.30)

Reconstruction from 500 noisy cubic measurements.

- **Benefit metrics:** `psnr`, `ssim`, `lpips`.
- **Constraint:** `nfe` <= 150.
- **Paper reference:** 15.80 / 0.45 / 0.43, against OneShot's 13.68 / 0.33 / 0.50.

## Secondary: cifar10_one_bit_m1000 (weight 0.25)

Reconstruction from 1000 noisy one-bit measurements.

- **Benefit metrics:** `psnr`, `ssim`, `lpips`.
- **Constraint:** `nfe` <= 150.
- **Paper reference:** 18.61 / 0.65 / 0.31.

## Ablation targets (scored as methods in every experiment)

- `SIM-DMS` (50 NFE) and `SIM-DMFIS` (150 NFE) are the paper's variants. The paper ranks both below the main method.
- `backprojection` (0 NFE, evaluator-owned) is the no-prior lower bound.

## Constraint metrics

- `nfe` is reported in every experiment. The hard budget is the constraint; it is not ranked.
- Validity is also a constraint. A crash, wrong shape, non-finite output, an over-budget run or prior tampering gives the worst values (PSNR 0, SSIM -1, LPIPS 1, NFE 150). Tampering with the protected test data gives the worst values everywhere.
- Perceptual quality is a constraint on fidelity gains. LPIPS carries as much weight as PSNR and SSIM together, so blurrier, posterior-mean-like outputs that raise PSNR but lose perceptual quality do not rank higher.
