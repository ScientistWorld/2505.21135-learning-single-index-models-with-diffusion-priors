# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side for copy-paste errors. The test entry point uses `eval/test`, writes `scoring/scores_test.json`, and selects the complementary deterministic half of each artifact set.
- Checked that both slices evaluate method-produced artifacts (`targets.pt`, `manifest.json`, and per-method `.pt` predictions) rather than regenerating the method inline.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports were present, and no nonzero scoring metric is shaped as agreement with the paper's reported values.
- Checked that `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` do not hardcode a method name; evaluators enumerate prediction artifacts and the test side can mirror train-scored method names when `scores_train.json` exists.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test shell entry points.

## Changed

- Added `median_psnr` and `p25_psnr` to both train and test evaluators. These lower-tail per-sample fidelity metrics make the split harder to game by improving only easy images while leaving difficult reconstructions poor.
- Added matching metric entries to `scoring/reference.json` for all existing experiments, with nonzero positive coefficients and descriptions.
- Added required `description` fields to the existing `psnr`, `ssim`, `nfe`, and `normalized_l1` metric entries in `scoring/reference.json`.
- Added explicit `slice`, `split_version`, `output_dirs`, and per-experiment `num_samples` metadata to train/test score outputs so generated artifacts cannot be confused across slices.
- Added reference-schema and metric-coverage checks inside both split evaluators. If `reference.json` lists a metric that the evaluator does not emit, the evaluator now fails instead of silently producing incomplete score files.

## Runtime Concerns For Runner Iteration

- I did not run the Python evaluators or any experiments in this design-only pass. The next runner should verify that `torch.quantile` is available in the installed PyTorch and that generated score JSON with the new top-level metadata is accepted by the scorer.
- The split remains a deterministic 50/50 sample split over existing output artifacts. This is lightweight and avoids re-running inference, but if an experiment output has very few samples, `p25_psnr` may be noisy. The runner should inspect the actual `num_samples` fields after evaluation.
- CIFAR output artifacts in this workspace currently include fewer methods than the paper-reported reference table. That is acceptable for method comparison, but the runner should ensure future methods provide sidecar or manifest `nfe` metadata for any new method names.
