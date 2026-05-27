# Experiment Overview

## digits_one_bit

Tests whether a solver can recover held-out images from compressed binary measurements when the nonlinearity is severe and non-smooth. The purpose is to measure the central recovery claim under the most challenging nonlinear observation model used in the paper.

## digits_cubic

Tests whether the same recovery setup remains effective when measurements pass through a smooth but strongly nonlinear cubic link. This establishes that success is not limited to binary quantization.

## cifar10_one_bit

Tests recovery on a color natural-image benchmark at the image size used in the paper's CIFAR-10 appendix. This setting checks whether the benchmark remains meaningful beyond the small grayscale sanity case.

## cifar10_cubic

Tests the color natural-image benchmark under a smooth but strongly nonlinear observation model. The purpose is to verify that the recovery protocol is not specialized to quantized measurements.
