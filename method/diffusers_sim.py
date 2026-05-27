"""SIM-DMIS with a pretrained Diffusers DDPM prior.

This mirrors the paper's computation on CIFAR-10: Gaussian SIM
backprojection, intermediate-time selection, partial inversion, and
unconditional DDIM-style sampling. The pretrained model predicts epsilon,
which is converted to the data-prediction form used by the paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from diffusers import DDIMScheduler, UNet2DModel


@dataclass
class DiffusersPrior:
    model: UNet2DModel
    scheduler: DDIMScheduler
    alpha_bar: torch.Tensor

    @classmethod
    def from_local(cls, model_dir: str, device: torch.device) -> "DiffusersPrior":
        model = UNet2DModel.from_pretrained(model_dir, use_safetensors=True).to(device)
        model.eval()
        scheduler = DDIMScheduler.from_pretrained(model_dir)
        alpha_bar = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
        return cls(model=model, scheduler=scheduler, alpha_bar=alpha_bar)

    def alpha_sigma(self, timestep: torch.Tensor | int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.as_tensor(timestep, device=like.device, dtype=torch.long)
        a_bar = self.alpha_bar[idx].to(device=like.device, dtype=like.dtype)
        alpha = torch.sqrt(a_bar.clamp_min(1e-12))
        sigma = torch.sqrt((1.0 - a_bar).clamp_min(1e-12))
        while alpha.ndim < like.ndim:
            alpha = alpha.unsqueeze(-1)
            sigma = sigma.unsqueeze(-1)
        return alpha, sigma

    def lambda_t(self, timestep: int, like: torch.Tensor) -> torch.Tensor:
        alpha, sigma = self.alpha_sigma(timestep, like)
        return torch.log(alpha.flatten()[0] / sigma.flatten()[0].clamp_min(1e-12))

    def timestep_for_noise_ratio(self, cs: float, m: int) -> int:
        target = cs / math.sqrt(m)
        alpha = torch.sqrt(self.alpha_bar.clamp_min(1e-12))
        sigma = torch.sqrt((1.0 - self.alpha_bar).clamp_min(1e-12))
        ratios = sigma / alpha
        return int(torch.argmin(torch.abs(ratios - target)).item())

    @torch.no_grad()
    def predict_x0(self, x_t: torch.Tensor, timestep: int) -> torch.Tensor:
        t = torch.full((x_t.shape[0],), timestep, device=x_t.device, dtype=torch.long)
        eps = self.model(x_t, t).sample
        alpha, sigma = self.alpha_sigma(timestep, x_t)
        return (x_t - sigma * eps) / alpha


def _flat_to_image(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], 3, 32, 32)


def _image_to_flat(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


@torch.no_grad()
def ddim_sample_step(prior: DiffusersPrior, x_s: torch.Tensor, s: int, t: int) -> torch.Tensor:
    x0 = prior.predict_x0(x_s, s)
    alpha_s, sigma_s = prior.alpha_sigma(s, x_s)
    alpha_t, sigma_t = prior.alpha_sigma(t, x_s)
    return (sigma_t / sigma_s) * x_s + sigma_t * (alpha_t / sigma_t - alpha_s / sigma_s) * x0


@torch.no_grad()
def ddim_invert_step(prior: DiffusersPrior, x_t: torch.Tensor, t: int, s: int) -> torch.Tensor:
    x0 = prior.predict_x0(x_t, t)
    alpha_t, sigma_t = prior.alpha_sigma(t, x_t)
    alpha_s, sigma_s = prior.alpha_sigma(s, x_t)
    return (sigma_s / sigma_t) * x_t + sigma_s * (alpha_s / sigma_s - alpha_t / sigma_t) * x0


@torch.no_grad()
def dm2m_invert_sequence(prior: DiffusersPrior, x: torch.Tensor, times: list[int]) -> torch.Tensor:
    prev_x0 = None
    prev_h = None
    for s, t in zip(times[:-1], times[1:]):
        if s == t:
            continue
        x0 = prior.predict_x0(x, s)
        if prev_x0 is None or prev_h is None:
            x = ddim_invert_step(prior, x, s, t)
        else:
            alpha_s, sigma_s = prior.alpha_sigma(s, x)
            alpha_t, sigma_t = prior.alpha_sigma(t, x)
            h = prior.lambda_t(t, x) - prior.lambda_t(s, x)
            r = prev_h / h
            denoised = (1.0 + 1.0 / (2.0 * r)) * x0 - (1.0 / (2.0 * r)) * prev_x0
            x = (sigma_t / sigma_s) * x - alpha_t * (torch.exp(-h) - 1.0) * denoised
        prev_x0 = x0
        prev_h = prior.lambda_t(t, x) - prior.lambda_t(s, x)
    return x


def _linspace_int(start: int, end: int, steps: int) -> list[int]:
    vals = torch.linspace(start, end, steps + 1).round().to(torch.long).tolist()
    vals[0] = start
    vals[-1] = end
    return [int(v) for v in vals]


@torch.no_grad()
def sim_dms_diffusers(
    prior: DiffusersPrior,
    backproj: torch.Tensor,
    m: int,
    steps: int,
    cs: float,
    cs_prime: float,
) -> torch.Tensor:
    t_star = prior.timestep_for_noise_ratio(cs, m)
    alpha_star, _ = prior.alpha_sigma(t_star, backproj)
    x = _flat_to_image(alpha_star.flatten()[0] * cs_prime * backproj)
    times = _linspace_int(t_star, 0, steps)
    for s, t in zip(times[:-1], times[1:]):
        if s == t:
            continue
        x = ddim_sample_step(prior, x, s, t)
    return _image_to_flat(x)


@torch.no_grad()
def sim_dmis_diffusers(
    prior: DiffusersPrior,
    backproj: torch.Tensor,
    m: int,
    inversion_steps: int,
    sampling_steps: int,
    cs: float,
    cs_prime: float,
) -> torch.Tensor:
    t_star = prior.timestep_for_noise_ratio(cs, m)
    alpha_star, _ = prior.alpha_sigma(t_star, backproj)
    x = _flat_to_image(alpha_star.flatten()[0] * cs_prime * backproj)
    x = dm2m_invert_sequence(prior, x, _linspace_int(t_star, 999, inversion_steps))
    for s, t in zip(_linspace_int(999, 0, sampling_steps)[:-1], _linspace_int(999, 0, sampling_steps)[1:]):
        if s == t:
            continue
        x = ddim_sample_step(prior, x, s, t)
    return _image_to_flat(x)


@torch.no_grad()
def sim_dmfis_diffusers(
    prior: DiffusersPrior,
    backproj: torch.Tensor,
    inversion_steps: int,
    sampling_steps: int,
    cs_prime: float,
) -> torch.Tensor:
    x = _flat_to_image(cs_prime * backproj)
    x = dm2m_invert_sequence(prior, x, _linspace_int(0, 999, inversion_steps))
    for s, t in zip(_linspace_int(999, 0, sampling_steps)[:-1], _linspace_int(999, 0, sampling_steps)[1:]):
        if s == t:
            continue
        x = ddim_sample_step(prior, x, s, t)
    return _image_to_flat(x)
