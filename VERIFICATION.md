# Verification Report (hardening iteration)

## Checks run

- **`python validate.py --post-design --compare` and `--post-reproducer`: all checks passed.** These cover:
  - import separation;
  - train/test independence;
  - no `shared/` references;
  - no hardcoded method names;
  - the train and test primary metrics differ;
  - scores are consistent with the paper.
- **Sanity job (`hardening/sanity.py`):**
  - The AlexNet weights classify CIFAR vehicles (top-5 0.54 vs 0.04 chance).
  - LPIPS, PSNR and SSIM order noise levels, blur and a wrong image correctly.
  - Measurements are deterministic.
  - The backprojection cosine is 0.313 (theory 0.306).
  - Prior denoising works, and its evaluations are counted.
- **Reference runs alone** produced `scoring/scores_test.json`, `scores_train.json` and `scores.json`. SIM-DMIS 1-bit m=500 is 16.66 dB, against the paper's 16.24.
- **Variants and shortcuts** went through both splits with paired bootstrap SEs (`hardening/results/summary.md`). Better variants score higher, weaker ones lower, and every shortcut ranks below the reference or fails.
- **Forged scores file plus a crashing solver:** worst values are written for the crasher.

## Final Judgment

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium-high
- Key limitations:
  - The SIM-DMS ablation gap is smaller than the paper's.
  - LPIPS scale differs from the paper's.
  - Only the CIFAR-10 appendix setting is reproduced.
