# Experiment Overview

All three experiments score every method in `solvers/` on the same kind of instance. Each instance is a hidden 32x32 colour natural image observed through Gaussian measurements and a nonlinear link, and the method returns a reconstruction. Each experiment reports pixel fidelity (PSNR, SSIM), perceptual distance (LPIPS) and the network evaluations used (NFE, with a hard budget of 150 per image).

## cifar10_one_bit

Recovery from 500 one-bit measurements (about 16% of the pixel count). The link is discontinuous and keeps only signs. This is the paper's headline setting and carries the largest weight. It establishes that a fixed pretrained image prior plus a small compute budget can turn sign-only data into faithful, natural-looking images. Its constraint side is that this happens within the 150-evaluation budget.

## cifar10_cubic

Recovery from 500 cubic measurements, where the link is smooth but strongly nonlinear and amplifies large projections. It checks that the approach is not specialised to quantisation and that one recovery procedure handles a different, unknown link.

## cifar10_one_bit_m1000

Recovery from 1000 one-bit measurements (about 32% of the pixel count). It checks that reconstructions improve with more measurements, in the paper's direction, under the same budget.
