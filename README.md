# Learning Single Index Models with Diffusion Priors

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.21135"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.21135-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.21135](https://arxiv.org/abs/2505.21135) |
|:---|:---|
| **Domain** | Computational imaging / inverse problems |
| **TL;DR** | The paper reconstructs images from unknown nonlinear compressed measurements using a diffusion prior, partial inversion, and unconditional sampling. |

## Summary

The paper studies recovery from measurements of the form `y=f(Ax*)`, where `f` may be unknown or discontinuous. Its main method, SIM-DMIS, uses the fact that `A^T y / m` behaves like a noisy version of the target direction, maps that proxy to an intermediate diffusion time, partially inverts to noise, and samples back. Experiments on FFHQ and ImageNet report stronger reconstructions than several posterior-sampling baselines with many fewer neural function evaluations.

## Problem

Recover a high-dimensional image signal from a small number of Gaussian nonlinear measurements when the elementwise nonlinear link function is unknown or difficult to use. The signal is identifiable only up to scale, so recovery is evaluated on normalized images under fixed measurement models.

## The paper's method

The paper proposes SIM-DMIS, a diffusion-prior reconstruction method for semi-parametric single-index measurements with unknown nonlinear links.

## Key results of the paper

- FFHQ 1-bit recovery: SIM-DMIS reports 19.87 PSNR with 150 NFEs.
- FFHQ cubic recovery: SIM-DMIS reports 17.56 PSNR with 150 NFEs.
- The scaled reproduction keeps the same computational protocol on bundled 8x8 digit images and adds a CIFAR-10 pretrained-DDPM setting matching the paper's appendix scale.

## Run it

```bash
pip install sciworld
sw research 2505.21135 --mode innovate --agent claude-code
sw evaluate 2505.21135
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

