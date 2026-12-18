# Scientist Constraints

## Fixed resources

- **Image prior.** The only learned image model a method may use is the provided frozen DDPM (`google/ddpm-cifar10-32`, through the `prior` argument or the same weights in `data/downloads/ddpm-cifar10-32`). Do not fine-tune or modify it. Do not use other pretrained networks, classifiers or feature extractors for reconstruction.
- **No image data at solve time or baked in.** Do not use image datasets, or anything estimated from them, to reconstruct. This includes CIFAR-10 itself, means, covariances, dictionaries, nearest-neighbour banks and trained regressors. Do not ship precomputed artifacts that stand in for network evaluations (for example banks of prior samples or cached trajectories). All use of the prior must happen inside `reconstruct` or at import and is counted.
- **Compute budget.** At most 150 network evaluations per image, counted by the evaluator and enforced per batch.

## Measurement protocol (fixed by the evaluator)

The Gaussian sensing matrix distribution, m, the noise level, the 1-bit and cubic links, the unit-norm [-1, 1] signal convention and the image size are fixed. A method receives (A, y, prior, task) and returns images. It does not choose or change the measurements.

## Evaluator integrity

Method code must not read, modify or work around the evaluator. That covers its modules, its counters, the protected `eval/test/` directory, the scores files and the prior's forward pass. Tampering that the evaluator detects scores the method as failed. Tampering it cannot detect is still out of bounds.

## Compliance Checklist

- [ ] Uses only the provided frozen DDPM as learned image knowledge
- [ ] Uses no image dataset, dataset statistics or precomputed sample banks
- [ ] Stays within 150 network evaluations per image
- [ ] Leaves the measurement protocol and the evaluator untouched
