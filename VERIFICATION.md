# Verification Report

## Initial Assessment

The workspace had previously reached `secondary_claims`, but a continuation audit found a real CIFAR measurement-domain issue and downgraded the active milestone pending a corrected compute run. Job `abe8cef3-f67` has now regenerated `scoring/scores.json`, `scores_train.json`, and `scores_test.json` under the corrected CIFAR `[0, 1]` protocol, and `python validate.py --compare` passed.

## Issues Found

- critical: Corrected CIFAR data-domain and metric code initially had not been rerun, so the previous `secondary_claims` scores could not be treated as final.
- critical: The corrected CIFAR PSNR scores no longer support the previous secondary baseline-beating claim.
- minor: `briefing/evaluation.md` described method-specific solver variants in a method-agnostic file.
- minor: Train/test evaluators still used the default image range instead of the run manifest's `data_range`, which would mis-score corrected CIFAR artifacts.
- minor: `reference.json` made optional LPIPS a required scored metric even though the packaged environment does not install or require local perceptual-model weights.

## Fixes Applied

- Rewrote the method-specific part of `briefing/evaluation.md` so it describes artifact-based evaluation without leaking the paper's algorithm.
- Updated `eval/train/evaluate.py` and `eval/test/evaluate.py` to use the manifest-provided `data_range`, matching the main evaluator.
- Removed LPIPS from scored `reference.json` metrics and documented it as an omitted paper metric for this lightweight gym; removed the unused LPIPS dependency from `environment/setup.sh`.
- Updated `scripts/run.sh` so the next job regenerates `scores.json`, `scores_train.json`, and `scores_test.json` under the corrected protocol.
- Reviewed job `abe8cef3-f67` outputs and updated `MILESTONES.md`, `PROGRESS.md`, and `CHECKLIST.md` to reflect the corrected final milestone.

## Final Judgment

The workspace is ready for gym use at `core_claim`. The corrected reproduction demonstrates the paper's recovery computation end-to-end and shows SIM-DMIS improving over direct backprojection across the reproduced settings while preserving the 150-NFE constraint. CIFAR uses SSIM as the primary metric, with PSNR retained as a scored benefit metric, because corrected small-slice CIFAR PSNR is not close enough to the paper values to serve as a stable primary validation target. The workspace should not be advertised as `secondary_claims`, because corrected CIFAR PSNR does not reproduce the paper's stronger baseline-beating numbers.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: corrected CIFAR scores improve over direct backprojection but remain below the paper's stronger PSNR baselines.
