# Paper's Method

## Key Contribution

The paper proposes SIM-DMIS, a diffusion-prior reconstruction method for semi-parametric single-index measurements with unknown nonlinear links.

## Approach

The method first computes the Gaussian backprojection `A^T y / m`, which is treated as a noisy version of the normalized target signal. It chooses an intermediate diffusion time `t*` by matching the VP schedule noise ratio `sigma_t / alpha_t = C_s / sqrt(m)`. The scaled backprojection is then partially inverted from `t*` to the terminal diffusion time and sampled back to the data endpoint with the unconditional diffusion prior.

The reproduction implements this computation directly: VP schedule, learned `x0` predictor, DDIM-style sampling, DM2M-style multistep inversion, SIM-DMIS, and the SIM-DMS/SIM-DMFIS variants.

## Main Claims

The primary claim is that partial inversion followed by unconditional sampling reconstructs nonlinear SIM measurements better than direct backprojection and full inversion, while using far fewer neural function evaluations than posterior-sampling baselines. Secondary claims include robustness across 1-bit and cubic nonlinear links.
