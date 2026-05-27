# Research Direction

## Research Problem

The benchmark asks how to reconstruct images from semi-parametric single-index measurements with unknown or inconvenient nonlinear links. Improvements should target the inverse-problem recovery procedure under the fixed measurement protocol.

## Core Contribution

The paper's contribution is using a diffusion prior through backprojection, intermediate-time interpretation, inversion, and sampling. Future work should remain in this approach family: diffusion-prior recovery from nonlinear compressed measurements.

## Approach Scope

Scientists may modify the time selection, scaling, inversion solver, sampler, denoiser training, or how the backprojection proxy is incorporated. The method should still use the provided diffusion-prior recovery setting rather than changing the task into supervised image-to-image regression.

## Out Of Bounds

Replacing the recovery procedure with a generic network trained end-to-end from measurements to images is out of scope. Changing the problem to classification, using a larger external pretrained generator, or training on additional image corpora is also out of scope.
