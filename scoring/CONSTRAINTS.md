# Scientist Constraints

## Fixed Resources

Use the provided 8x8 grayscale digits resource for the digits experiments and the provided CIFAR-10 32x32 image-prior resource for the CIFAR experiments. Do not switch to larger external generators, classifier-conditioned generators, or additional image priors; those would change the resource scale rather than improve the recovery method.

## Data

Use only the sklearn bundled digits dataset through `data/digits_sim.py` and CIFAR-10 through `data/cifar10_sim.py`. Do not add other labeled or unlabeled image datasets for training or evaluation.

## Measurements

Keep the Gaussian sensing matrix distribution, measurement ratio, noise level, and 1-bit/cubic link definitions fixed for submitted scores. The benchmark is about recovery from this nonlinear SIM protocol, not changing the acquisition problem.

## Compliance Checklist

- [ ] Uses only the bundled sklearn digits data and downloaded CIFAR-10 data
- [ ] Keeps the selected benchmark's fixed image dimensionality
- [ ] Uses the fixed Gaussian 1-bit and cubic measurement protocols
- [ ] Does not use external pretrained image generators or datasets
