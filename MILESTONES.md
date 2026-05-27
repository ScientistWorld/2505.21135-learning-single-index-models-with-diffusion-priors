# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 00:00] - none
- Read the paper and identified SIM-DMIS as the core algorithm.
- Implemented scaled method/evaluation code and prepared the first compute job.

### [2026-05-27 16:55] - core_claim
- Job `9055ca4a-7b3` ran the SIM-DMIS pipeline end to end on 1-bit and cubic nonlinear measurements.
- SIM-DMIS improved substantially over direct backprojection and full inversion on both scaled experiments.

### [2026-05-27 16:58] - core_claim
- Job `1bf1faa8-997` reran the pipeline with corrected 150-NFE accounting.
- `python validate.py --compare` passed, and final scores are written in `scoring/scores.json`.

## Stop Justification
- Stopping at `core_claim`: the paper's actual algorithmic pipeline is implemented and supports the central claim on a scaled, reusable benchmark. Higher milestones require substantially larger FFHQ/ImageNet pretrained-model reproduction.
