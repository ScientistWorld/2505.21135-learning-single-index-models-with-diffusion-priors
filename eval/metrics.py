from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _per_image_mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x - y).pow(2).flatten(1).mean(dim=1)


def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> float:
    mse = _per_image_mse(x, y).mean().item()
    if mse <= 0:
        return float("inf")
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def psnr_quantiles(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> tuple[float, float]:
    mse = _per_image_mse(x, y).clamp_min(1e-12)
    vals = 20.0 * math.log10(data_range) - 10.0 * torch.log10(mse)
    return float(vals.median().item()), float(torch.quantile(vals, 0.25).item())


def _ssim_window(channels: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    coords = torch.arange(7, dtype=dtype, device=device) - 3
    kernel_1d = torch.exp(-(coords**2) / (2 * 1.5**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d.expand(channels, 1, 7, 7).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> float:
    channels = x.shape[1]
    window = _ssim_window(channels, x.dtype, x.device)
    pad = 3
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ).clamp_min(1e-12)
    return float(score.mean().item())


def normalized_l1(x: torch.Tensor, y: torch.Tensor) -> float:
    data_range = float((y.max() - y.min()).clamp_min(1.0).item())
    return float((x - y).abs().mean().div(data_range).item())


def _lpips(pred: torch.Tensor, target: torch.Tensor, data_range: float) -> float | None:
    if pred.shape[-1] < 32 or pred.shape[-2] < 32:
        return None
    try:
        import lpips  # type: ignore
    except Exception:
        return None
    x = pred
    y = target
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
        y = y.repeat(1, 3, 1, 1)
    if data_range == 1.0:
        x = x * 2.0 - 1.0
        y = y * 2.0 - 1.0
    try:
        model = lpips.LPIPS(net="alex", verbose=False)
    except Exception:
        return None
    with torch.no_grad():
        vals = []
        for start in range(0, x.shape[0], 8):
            vals.append(model(x[start : start + 8], y[start : start + 8]).flatten())
        return float(torch.cat(vals).mean().item())


def evaluate_pair(pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0) -> dict[str, float]:
    median, p25 = psnr_quantiles(pred, target, data_range=data_range)
    metrics = {
        "psnr": psnr(pred, target, data_range=data_range),
        "median_psnr": median,
        "p25_psnr": p25,
        "ssim": ssim(pred, target, data_range=data_range),
        "normalized_l1": normalized_l1(pred, target),
    }
    lpips_score = _lpips(pred, target, data_range)
    if lpips_score is not None:
        metrics["lpips"] = lpips_score
    return metrics
