from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> float:
    mse = F.mse_loss(x, y).item()
    if mse <= 0:
        return float("inf")
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def _global_ssim_one(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    xf = x.flatten()
    yf = y.flatten()
    mux = xf.mean()
    muy = yf.mean()
    vx = ((xf - mux) ** 2).mean()
    vy = ((yf - muy) ** 2).mean()
    cov = ((xf - mux) * (yf - muy)).mean()
    return ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2))


def ssim(x: torch.Tensor, y: torch.Tensor) -> float:
    vals = [_global_ssim_one(a, b) for a, b in zip(x, y)]
    return float(torch.stack(vals).mean().item())


def normalized_l1(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x - y).abs().mean().div(2.0).item())


def evaluate_pair(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    return {
        "psnr": psnr(pred, target),
        "ssim": ssim(pred, target),
        "normalized_l1": normalized_l1(pred, target),
    }
