# Paper's Method (high level)

## Key Contribution

The paper proposes training-free solvers for semi-parametric single-index measurements. They need only the measurements, the Gaussian sensing matrix and an unconditional pretrained diffusion model. They do not use the link function's form or derivative, and they spend a small, fixed number of network evaluations: 150 for the main method, 50 for a cheaper variant.

## Reference implementation in this gym

- `solvers/SIM-DMIS.py` is the paper's main method, with the paper's CIFAR-10 constants (150 NFE). It is the reference.
- `solvers/SIM-DMS.py` is the paper's cheaper variant (50 NFE).
- `solvers/SIM-DMFIS.py` is the paper's full-inversion variant (150 NFE).
- `method/` holds their shared building blocks; `method/settings.py` holds the constants.

## Main Claims

- The proposed method beats posterior-sampling baselines on PSNR, SSIM and LPIPS at the same measurement count while using far fewer network evaluations. The CIFAR-10 1-bit m = 500 numbers are 16.24 / 0.55 / 0.40 at 150 NFE, against QCS-SGM's 8.40 / 0.25 / 0.55 at 1160 NFE.
- It works for both a discontinuous link (1-bit) and a smooth one (cubic), and improves with more measurements.
- The main method beats its cheaper variant and its full-inversion variant.
