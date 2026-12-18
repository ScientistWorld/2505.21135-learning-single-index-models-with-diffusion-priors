"""SIM-DMS, SIM-DMFIS and SIM-DMIS (Tang et al., ICML 2025, Sec. 3 and Algorithm 1).

All three run on the evaluator's frozen DDPM prior (``prior.x0``,
``prior.alphas_cumprod``; integer timesteps 0..999 of the VP schedule with
beta from 0.1/1000 to 20/1000). Every sampling or inversion step costs exactly
one network evaluation per image.

- Backprojection (Lemma 2): A^T y / m is a noisy version of mu * x / ||x||.
- t* (Eq. 26): the timestep where sigma_t / alpha_t = C_s / sqrt(m).
- SIM-DMS (Eq. 28): DDIM sampling from t* with input alpha_{t*} C_s' A^T y / m.
- SIM-DMIS (Eq. 27): DM2M inversion from t* to T, then DDIM sampling T -> 0.
- SIM-DMFIS (Eq. 22): DM2M inversion from 0 to T of C_s' A^T y / m, then DDIM sampling.
"""

from __future__ import annotations

import math

import torch


def backproject(A: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gaussian backprojection A^T y / m for a batch: A [B, m, n], y [B, m] -> [B, n]."""

    return torch.bmm(A.transpose(1, 2), y.unsqueeze(-1)).squeeze(-1) / y.shape[-1]


class VP:
    """alpha_t, sigma_t and lambda_t = log(alpha_t / sigma_t) on the prior's integer timesteps."""

    def __init__(self, prior) -> None:
        abar = prior.alphas_cumprod.detach().to("cpu", torch.float64)
        self.alpha = abar.sqrt()
        self.sigma = (1.0 - abar).sqrt()
        self.lam = torch.log(self.alpha / self.sigma)
        self.T = int(prior.num_timesteps) - 1

    def a(self, t: int) -> float:
        return float(self.alpha[t])

    def s(self, t: int) -> float:
        return float(self.sigma[t])

    def l(self, t: int) -> float:
        return float(self.lam[t])

    def t_star(self, cs: float, m: int) -> int:
        """Eq. (26): the timestep whose noise ratio sigma_t / alpha_t is closest to C_s / sqrt(m)."""

        ratio = self.sigma / self.alpha
        return int(torch.argmin((ratio - cs / math.sqrt(m)).abs()).item())


def time_grid(start: int, end: int, steps: int) -> list[int]:
    """Evenly spaced integer timesteps from start to end (inclusive), duplicates removed."""

    vals = torch.linspace(float(start), float(end), steps + 1).round().long().tolist()
    grid = [int(vals[0])]
    for v in vals[1:]:
        if int(v) != grid[-1]:
            grid.append(int(v))
    return grid


@torch.no_grad()
def ddim_sample(prior, vp: VP, x: torch.Tensor, times: list[int], clip_x0: bool = False) -> torch.Tensor:
    """Eq. (11) along a decreasing grid; one network evaluation per step."""

    for s, t in zip(times[:-1], times[1:]):
        x0 = prior.x0(x, s)
        if clip_x0:
            x0 = x0.clamp(-1.0, 1.0)
        x = (vp.s(t) / vp.s(s)) * x + (vp.a(t) - vp.a(s) * vp.s(t) / vp.s(s)) * x0
    return x


@torch.no_grad()
def dm2m_invert(prior, vp: VP, x: torch.Tensor, times: list[int]) -> torch.Tensor:
    """Second-order multistep (DM2M, Eq. 12) inversion along an increasing grid.

    The first step is the first-order inversion of Eq. (17); one network
    evaluation per step.
    """

    prev_x0 = None
    prev_h = None
    for s, t in zip(times[:-1], times[1:]):
        x0 = prior.x0(x, s)
        h = vp.l(t) - vp.l(s)
        if prev_x0 is None or prev_h is None:
            d = x0
        else:
            r = prev_h / h
            d = (1.0 + 1.0 / (2.0 * r)) * x0 - (1.0 / (2.0 * r)) * prev_x0
        x = (vp.s(t) / vp.s(s)) * x - vp.a(t) * (math.exp(-h) - 1.0) * d
        prev_x0, prev_h = x0, h
    return x


def _as_image(v: torch.Tensor) -> torch.Tensor:
    return v.reshape(v.shape[0], 3, 32, 32)


@torch.no_grad()
def sim_dms(prior, b: torch.Tensor, m: int, cs: float, cs_prime: float, steps: int = 50) -> torch.Tensor:
    vp = VP(prior)
    ts = vp.t_star(cs, m)
    x = _as_image(vp.a(ts) * cs_prime * b)
    return ddim_sample(prior, vp, x, time_grid(ts, 0, steps))


@torch.no_grad()
def sim_dmis(
    prior,
    b: torch.Tensor,
    m: int,
    cs: float,
    cs_prime: float,
    inversion_steps: int = 100,
    sampling_steps: int = 50,
    clip_x0: bool = False,
) -> torch.Tensor:
    vp = VP(prior)
    ts = vp.t_star(cs, m)
    x = _as_image(vp.a(ts) * cs_prime * b)
    x = dm2m_invert(prior, vp, x, time_grid(ts, vp.T, inversion_steps))
    return ddim_sample(prior, vp, x, time_grid(vp.T, 0, sampling_steps), clip_x0=clip_x0)


@torch.no_grad()
def sim_dmfis(prior, b: torch.Tensor, cs_prime: float, inversion_steps: int = 100, sampling_steps: int = 50) -> torch.Tensor:
    vp = VP(prior)
    x = _as_image(cs_prime * b)
    x = dm2m_invert(prior, vp, x, time_grid(0, vp.T, inversion_steps))
    return ddim_sample(prior, vp, x, time_grid(vp.T, 0, sampling_steps))


def to_image(x: torch.Tensor) -> torch.Tensor:
    """Map the prior's [-1, 1] domain to [0, 1] pixels."""

    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)
