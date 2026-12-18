# Problem Definition

## Research Question

Recover a 32x32 colour natural image from m << n = 3072 Gaussian measurements that pass through a nonlinear link:

- 1-bit: y = sign(A x + e)
- cubic: y = (A x)^3 + e

A has i.i.d. N(0, 1) entries and e ~ N(0, 0.05^2 I). Only a pretrained unconditional diffusion model (DDPM, CIFAR-10, 32x32) is available as image knowledge, and only a small budget of network evaluations is allowed.

The measured signal x is the image in [-1, 1] pixel units (2 * pixel - 1), normalised to unit Euclidean norm. Single-index measurements carry no information about the norm of x. The image's scale and offset in [0, 1] pixels therefore have to come from the prior.

## Task Per Instance

The solver receives:

- the sensing matrix A (m x 3072);
- the measurements y (m values);
- the frozen diffusion prior;
- a small task description: link name, m, noise level, NFE budget.

It returns a 3x32x32 image with pixel values in [0, 1]. It does not see the image, the noise, or any information about which images are used.

## Fixed Settings

| experiment | link | m | noise sigma | NFE budget per image |
|---|---|---|---|---|
| cifar10_one_bit | 1-bit | 500 | 0.05 | 150 |
| cifar10_cubic | cubic | 500 | 0.05 | 150 |
| cifar10_one_bit_m1000 | 1-bit | 1000 | 0.05 | 150 |

## Why It Matters

Quantised, saturated and other nonlinear sensors are common. A solver should produce faithful and perceptually plausible images without having to know or differentiate the sensor nonlinearity, and at a fraction of the compute of posterior-sampling methods.

## Success Criteria

High PSNR and SSIM (pixel fidelity) and low LPIPS (perceptual distance) against the hidden images. Every run must stay within 150 network evaluations per image.
