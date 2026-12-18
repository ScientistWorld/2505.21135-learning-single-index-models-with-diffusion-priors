# Progress

## What Works

The gym is the paper's CIFAR-10 appendix setting, rebuilt in the hardening iteration (see `HARDENING.md`).

- `method/sim_ddpm.py` implements the paper's computation:
  - Gaussian backprojection;
  - t* from Eq. 26;
  - DM2M second-order inversion;
  - DDIM sampling;
  - SIM-DMIS (Eq. 27), SIM-DMS (Eq. 28) and SIM-DMFIS (Eq. 22).

  It runs on the public `google/ddpm-cifar10-32` DDPM. `method/settings.py` holds the paper's constants (C_s = 55, C_s' = 50 for 1-bit).
- `solvers/SIM-DMIS.py` (reference), `solvers/SIM-DMS.py` and `solvers/SIM-DMFIS.py` plug into the evaluator's interface `reconstruct(A, y, prior, task)`.
- The evaluators in `eval/train/` and `eval/test/` are separate copies.
  - They own the problem: hidden random views of CIFAR-10 test images, Gaussian A, noise, and the 1-bit and cubic links.
  - They count network evaluations: 150 per image per batch.
  - They score PSNR, SSIM, LPIPS and NFE, and fail closed.
  - They never import `method/`.

## Results (hidden test, 512 instances per experiment, 150 NFE)

| experiment | SIM-DMIS PSNR / SSIM / LPIPS | paper | backprojection |
|---|---|---|---|
| 1-bit m=500 | 16.66 / 0.522 / 0.090 | 16.24 / 0.55 / 0.40 | 10.91 / 0.112 / 0.399 |
| cubic m=500 | 18.19 / 0.515 / 0.171 | 15.80 / 0.45 / 0.43 | 10.92 / 0.113 / 0.398 |
| 1-bit m=1000 | 17.34 / 0.599 / 0.069 | 18.61 / 0.65 / 0.31 | 11.63 / 0.160 / 0.343 |

- SIM-DMFIS fails, as the paper reports: about 7 dB.
- SIM-DMS is slightly below SIM-DMIS (rank −0.013 ± 0.004), a smaller gap than the paper's.
- A variant tuned on the train split beats the reference by +0.45 ± 0.018.
- All tested shortcuts rank below the reference or fail.

## Issues

- The SIM-DMS gap is small.
- LPIPS is on a different scale from the paper's.
- The cubic constants are not from the paper (it gives none for CIFAR).
- The FFHQ / ImageNet 256x256 tables are not reproduced.

## Deviations from Paper

- The hidden images are random views of CIFAR-10 test images: 512 per experiment, against the paper's 100 unmodified images.
- The ranking weights are PSNR 0.5, SSIM 0.5, LPIPS 1.0.
- The paper's external baselines (QCS-SGM, DPS, DAPS, OneShot) are not rerun; their numbers are in `scoring/reference.json`.
