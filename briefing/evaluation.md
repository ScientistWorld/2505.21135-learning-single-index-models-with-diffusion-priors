# Evaluation

## How to submit a method

Put one Python file per method in `solvers/`, e.g. `solvers/my_method.py`, defining

```python
def reconstruct(A, y, prior, task):
    # A: float32 [B, m, 3072] on the GPU; y: float32 [B, m]
    # returns [B, 3, 32, 32] (or [B, 3072]) with pixels in [0, 1]
```

Rules for solver files:

- Every `*.py` file in `solvers/` whose name does not start with `_` is a method, scored under its file name.
- Code may import from `method/`, `data/` and installed packages.
- `task` is a dict with keys `experiment`, `link`, `m`, `n`, `sigma`, `nfe_budget` and `image_shape`.

`prior` is the frozen pretrained DDPM `google/ddpm-cifar10-32`:

- Images live in [-1, 1] with shape [B, 3, 32, 32].
- Timesteps are integers 0..999 of the linear-beta VP schedule (beta from 1e-4 to 0.02).
- `prior.alphas_cumprod[t]` is alpha_t^2.
- `prior.eps(x_t, t)` returns the noise prediction.
- `prior.x0(x_t, t)` returns the implied clean image.
- `prior.unet` is the underlying `diffusers.UNet2DModel`.

## Running the evaluation

- `bash scripts/evaluate_train.sh` scores every method on the visible train split (256 instances per experiment) and writes `scoring/scores_train.json`. `scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` scores every method on the hidden test split (512 instances per experiment) and writes `scoring/scores_test.json`.
- Both splits use the same experiments, view family and measurement model. They differ only in the images, matrices and noise.

The evaluator builds everything itself: it picks the images, generates A and the noise, computes y, counts network evaluations, and compares the returned images with the hidden ones. Nothing a solver writes (files, numbers, flags) is read back. An evaluator-owned `backprojection` baseline (no network) is always included.

## Metrics (per experiment, mean over instances)

| metric | direction | ranking coefficient | notes |
|---|---|---|---|
| `psnr` | higher | 0.5 | on [0, 1] pixels, capped at 100 dB |
| `ssim` | higher | 0.5 | 11x11 Gaussian window, sigma 1.5 |
| `lpips` | lower | 1.0 | LPIPS v0.1, AlexNet, native 32x32 |
| `nfe` | lower | 0 (reported) | network evaluations per image |

PSNR and SSIM both measure pixel fidelity, so together they carry the same weight as the perceptual metric. Experiment weights are 0.45 (cifar10_one_bit), 0.30 (cifar10_cubic) and 0.25 (cifar10_one_bit_m1000).

## The compute budget (hard constraint)

Every network evaluation made while a solver is imported or runs is counted. That includes evaluations through `prior`, through a second copy of the model, or through a private copy of the network code.

- The cost is the number of images passed through the network.
- Import-time evaluations are spread over all instances.
- The budget of 150 evaluations per image applies to every batch of 64 instances separately.

## Failure rules

Any of the following gives that experiment the worst value in every metric: PSNR 0, SSIM -1, LPIPS 1, NFE 150.

- exceeding the budget;
- crashing;
- returning the wrong shape or non-finite values;
- modifying the prior or the evaluation counter.

A method that modifies the protected test data directory while it runs gets the worst values in every experiment. If the data or the prior fail their checksum, every method gets the worst values.
