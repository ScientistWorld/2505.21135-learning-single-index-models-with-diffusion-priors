# Scientist Constraints

## Model And Prior

Use the provided 8x8 grayscale digits diffusion-prior setting and the same image dimensionality. Do not switch to a larger pretrained image generator, a classifier-conditioned generator, or external image priors; those would change the resource scale rather than improve the recovery method.

## Data

Use only the sklearn bundled digits dataset through `data/digits_sim.py`. Do not add external labeled or unlabeled image datasets for training or evaluation.

## Measurements

Keep the Gaussian sensing matrix distribution, measurement ratio, noise level, and 1-bit/cubic link definitions fixed for submitted scores. The benchmark is about recovery from this nonlinear SIM protocol, not changing the acquisition problem.

## Compliance Checklist

- [ ] Uses only the bundled sklearn digits data
- [ ] Keeps 8x8 grayscale image dimensionality
- [ ] Uses the fixed Gaussian 1-bit and cubic measurement protocols
- [ ] Does not use external pretrained image generators or datasets
