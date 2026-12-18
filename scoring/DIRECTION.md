# Research Direction

## Research Problem

How can a fixed, unconditional diffusion prior be used to reconstruct images from few Gaussian measurements behind an unknown or non-differentiable nonlinearity, with both high fidelity and natural appearance, under a small fixed compute budget?

## Allowed Direction

Improve the recovery procedure that maps (A, y) and the frozen prior to an image. Examples:

- better use of the measurements;
- better calibration of scale and noise level;
- better use of the network evaluations, such as samplers, inversion, guidance or consistency steps;
- better handling of the two links.

Any approach is in scope as long as it uses only the provided prior as image knowledge and stays within the budget. That includes procedures that never use the link's derivative and ones that exploit the link's form.

## Approach Scope

Gains should be real improvements in reconstruction. Trading perceptual quality for PSNR (for example by averaging toward blurry estimates) is weighed by the ranking and does not count as an improvement on its own. Methods should work on unseen images; the hidden test uses different images, matrices and noise from the visible split.

## Out Of Bounds

- Supervised measurement-to-image networks, or any reconstruction trained on image data.
- Dataset statistics, lookups or nearest-neighbour search over images.
- Additional pretrained models.
- Precomputed sample banks.
- Exceeding or hiding network evaluations.
- Reading the hidden test data.
- Changing the measurement model.
