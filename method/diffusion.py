"""Small VP diffusion prior and SIM-DMIS reconstruction.

This implements the paper's core computation at reduced image scale:
Gaussian SIM backprojection, theoretically chosen intermediate diffusion
time, partial diffusion inversion, and a final unconditional sampling pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class VPSchedule:
    beta_min: float = 0.1
    beta_max: float = 20.0
    eps: float = 1e-3
    t_max: float = 1.0

    def integral_beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t.pow(2)

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * self.integral_beta(t))

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((1.0 - self.alpha(t).pow(2)).clamp_min(1e-12))

    def alpha_sigma(self, t: torch.Tensor, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.alpha(t).to(like.device, like.dtype)
        s = self.sigma(t).to(like.device, like.dtype)
        while a.ndim < like.ndim:
            a = a.unsqueeze(-1)
            s = s.unsqueeze(-1)
        return a, s

    def t_for_noise_ratio(self, cs: float, m: int, device: torch.device) -> torch.Tensor:
        target = cs / math.sqrt(m)
        lo = torch.tensor(self.eps, device=device)
        hi = torch.tensor(self.t_max, device=device)
        for _ in range(64):
            mid = (lo + hi) / 2
            ratio = self.sigma(mid) / self.alpha(mid)
            hi = torch.where(ratio > target, mid, hi)
            lo = torch.where(ratio <= target, mid, lo)
        return (lo + hi) / 2

    def lambda_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.log(self.alpha(t) / self.sigma(t).clamp_min(1e-12))


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0, math.log(1000), half, device=t.device, dtype=t.dtype)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        return self.net(emb)


class X0Predictor(nn.Module):
    """Compact denoiser that predicts clean x0 from x_t and t."""

    def __init__(self, dim: int = 64, hidden: int = 256):
        super().__init__()
        self.time = TimeEmbedding(hidden)
        self.net = nn.Sequential(
            nn.Linear(dim + hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
            nn.Tanh(),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x_t.shape[0])
        return self.net(torch.cat([x_t, self.time(t)], dim=1))


def train_step(model: nn.Module, x0: torch.Tensor, schedule: VPSchedule, optimizer: torch.optim.Optimizer) -> float:
    b = x0.shape[0]
    flat = x0.reshape(b, -1)
    t = torch.rand(b, device=x0.device) * (schedule.t_max - schedule.eps) + schedule.eps
    noise = torch.randn_like(flat)
    alpha, sigma = schedule.alpha_sigma(t, flat)
    x_t = alpha * flat + sigma * noise
    pred = model(x_t, t)
    loss = (pred - flat).pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


@torch.no_grad()
def ddim_sample_step(model: nn.Module, x_s: torch.Tensor, s: torch.Tensor, t: torch.Tensor, schedule: VPSchedule) -> torch.Tensor:
    """First-order DDIM/probability-flow step from larger time s to smaller time t."""

    x0 = model(x_s, s.expand(x_s.shape[0]))
    alpha_s, sigma_s = schedule.alpha_sigma(s.expand(x_s.shape[0]), x_s)
    alpha_t, sigma_t = schedule.alpha_sigma(t.expand(x_s.shape[0]), x_s)
    return (sigma_t / sigma_s) * x_s + sigma_t * (alpha_t / sigma_t - alpha_s / sigma_s) * x0


@torch.no_grad()
def ddim_invert_step(model: nn.Module, x_t: torch.Tensor, t: torch.Tensor, s: torch.Tensor, schedule: VPSchedule) -> torch.Tensor:
    """First-order numerical inversion from smaller time t to larger time s."""

    x0 = model(x_t, t.expand(x_t.shape[0]))
    alpha_t, sigma_t = schedule.alpha_sigma(t.expand(x_t.shape[0]), x_t)
    alpha_s, sigma_s = schedule.alpha_sigma(s.expand(x_t.shape[0]), x_t)
    return (sigma_s / sigma_t) * x_t + sigma_s * (alpha_s / sigma_s - alpha_t / sigma_t) * x0


@torch.no_grad()
def dm2m_invert_sequence(model: nn.Module, x: torch.Tensor, times: torch.Tensor, schedule: VPSchedule) -> torch.Tensor:
    """Second-order multistep inversion along an increasing time grid.

    This applies the DM2M update from the paper's Eq. 12 to the reverse
    integration direction used for diffusion inversion. The first step falls
    back to the first-order update because no previous model evaluation exists.
    """

    prev_x0 = None
    prev_h = None
    for i in range(len(times) - 1):
        s = times[i]
        t = times[i + 1]
        x0 = model(x, s.expand(x.shape[0]))
        if prev_x0 is None or prev_h is None:
            x = ddim_invert_step(model, x, s, t, schedule)
        else:
            alpha_s, sigma_s = schedule.alpha_sigma(s.expand(x.shape[0]), x)
            alpha_t, sigma_t = schedule.alpha_sigma(t.expand(x.shape[0]), x)
            h = schedule.lambda_t(t) - schedule.lambda_t(s)
            r = prev_h / h
            denoised = (1.0 + 1.0 / (2.0 * r)) * x0 - (1.0 / (2.0 * r)) * prev_x0
            x = (sigma_t / sigma_s) * x - alpha_t * (torch.exp(-h) - 1.0) * denoised
        prev_x0 = x0
        prev_h = schedule.lambda_t(t) - schedule.lambda_t(s)
    return x


@torch.no_grad()
def sim_dms(
    model: nn.Module,
    backproj: torch.Tensor,
    m: int,
    schedule: VPSchedule,
    steps: int,
    cs: float,
    cs_prime: float,
) -> torch.Tensor:
    t_star = schedule.t_for_noise_ratio(cs, m, backproj.device)
    times = torch.linspace(float(t_star), schedule.eps, steps + 1, device=backproj.device)
    alpha_star = schedule.alpha(t_star).to(backproj.device, backproj.dtype)
    x = alpha_star * cs_prime * backproj
    for i in range(steps):
        x = ddim_sample_step(model, x, times[i], times[i + 1], schedule)
    return x


@torch.no_grad()
def sim_dmfis(
    model: nn.Module,
    backproj: torch.Tensor,
    schedule: VPSchedule,
    steps: int,
    cs_prime: float,
    sampling_steps: int | None = None,
) -> torch.Tensor:
    """Full inversion then sampling variant.

    The paper reports 150 total NFEs for full inversion/sampling variants.
    In this scaled benchmark the default runner uses 100 inversion steps plus
    50 sampling steps.
    """

    sample_steps = sampling_steps if sampling_steps is not None else steps
    times_up = torch.linspace(schedule.eps, schedule.t_max, steps + 1, device=backproj.device)
    x = cs_prime * backproj
    x = dm2m_invert_sequence(model, x, times_up, schedule)
    times_down = torch.linspace(schedule.t_max, schedule.eps, sample_steps + 1, device=backproj.device)
    for i in range(sample_steps):
        x = ddim_sample_step(model, x, times_down[i], times_down[i + 1], schedule)
    return x


@torch.no_grad()
def sim_dmis(
    model: nn.Module,
    backproj: torch.Tensor,
    m: int,
    schedule: VPSchedule,
    inversion_steps: int,
    sampling_steps: int,
    cs: float,
    cs_prime: float,
) -> torch.Tensor:
    t_star = schedule.t_for_noise_ratio(cs, m, backproj.device)
    alpha_star = schedule.alpha(t_star).to(backproj.device, backproj.dtype)
    x = alpha_star * cs_prime * backproj
    times_up = torch.linspace(float(t_star), schedule.t_max, inversion_steps + 1, device=backproj.device)
    x = dm2m_invert_sequence(model, x, times_up, schedule)
    times_down = torch.linspace(schedule.t_max, schedule.eps, sampling_steps + 1, device=backproj.device)
    for i in range(sampling_steps):
        x = ddim_sample_step(model, x, times_down[i], times_down[i + 1], schedule)
    return x
