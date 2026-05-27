"""Shared data and measurement utilities for SIM recovery experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch.utils.data import DataLoader, TensorDataset


IMAGE_SHAPE = (1, 8, 8)
DIM = 64


@dataclass(frozen=True)
class DigitsSplit:
    train: torch.Tensor
    test: torch.Tensor


def load_digits_split(test_count: int = 128, seed: int = 0) -> DigitsSplit:
    """Return sklearn digits images normalized to [-1, 1]."""

    digits = load_digits()
    x = digits.images.astype("float32") / 16.0
    x = x[:, None, :, :] * 2.0 - 1.0
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    test_idx = order[:test_count]
    train_idx = order[test_count:]
    return DigitsSplit(
        train=torch.from_numpy(x[train_idx]),
        test=torch.from_numpy(x[test_idx]),
    )


def train_loader(batch_size: int, seed: int = 0) -> DataLoader:
    split = load_digits_split(seed=seed)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(split.train),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        drop_last=True,
    )


def test_images(count: int, seed: int = 0) -> torch.Tensor:
    return load_digits_split(test_count=max(count, 128), seed=seed).test[:count]


def flatten_unit(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)


def unflatten_from_unit(x_unit: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    flat = x_unit * target_norm.reshape(-1, 1)
    return flat.reshape(-1, *IMAGE_SHAPE).clamp(-1.0, 1.0)


def make_measurements(
    x_unit: torch.Tensor,
    ratio: float,
    model: str,
    sigma: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate Gaussian SIM measurements y=f(Ax), one image at a time.

    Returns:
        A: tensor of shape (batch, m, n)
        y: tensor of shape (batch, m)
    """

    batch, n = x_unit.shape
    m = max(4, int(round(ratio * n)))
    gen = torch.Generator(device=x_unit.device).manual_seed(seed)
    a = torch.randn(batch, m, n, generator=gen, device=x_unit.device)
    ax = torch.bmm(a, x_unit.unsqueeze(-1)).squeeze(-1)
    noise = sigma * torch.randn(batch, m, generator=gen, device=x_unit.device)
    if model == "one_bit":
        y = torch.sign(ax + noise)
        y[y == 0] = 1
    elif model == "cubic":
        y = ax.pow(3) + noise
    else:
        raise ValueError(f"unknown measurement model: {model}")
    return a, y


def backproject(a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.bmm(a.transpose(1, 2), y.unsqueeze(-1)).squeeze(-1) / y.shape[1]


def save_image_grid(path: str | Path, images: torch.Tensor, max_images: int = 16) -> None:
    """Save a small diagnostic grid without depending on torchvision."""

    from PIL import Image

    imgs = images[:max_images].detach().cpu().clamp(-1, 1)
    imgs = ((imgs + 1) * 127.5).to(torch.uint8).squeeze(1).numpy()
    cols = int(np.ceil(np.sqrt(len(imgs))))
    rows = int(np.ceil(len(imgs) / cols))
    canvas = np.zeros((rows * 8, cols * 8), dtype=np.uint8)
    for idx, img in enumerate(imgs):
        r, c = divmod(idx, cols)
        canvas[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8] = img
    Image.fromarray(canvas, mode="L").resize((cols * 64, rows * 64), Image.Resampling.NEAREST).save(path)
