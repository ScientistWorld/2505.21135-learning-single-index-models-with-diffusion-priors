"""CIFAR-10 loading and SIM measurement utilities.

The paper reports CIFAR-10 appendix experiments at 32x32 resolution. This
module keeps data handling independent from the method implementation.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


IMAGE_SHAPE = (3, 32, 32)
DIM = 3 * 32 * 32


def _load_batch(path: Path) -> torch.Tensor:
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    arr = obj["data"].astype("float32").reshape(-1, 3, 32, 32) / 255.0
    return torch.from_numpy(arr * 2.0 - 1.0)


def load_test_images(root: str | Path = "data/downloads/cifar-10", count: int = 16, seed: int = 0) -> torch.Tensor:
    root = Path(root)
    x = _load_batch(root / "test_batch")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))[:count]
    return x[torch.from_numpy(idx)]


def flatten_unit(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)


def unflatten_from_unit(x_unit: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    flat = x_unit * target_norm.reshape(-1, 1)
    return flat.reshape(-1, *IMAGE_SHAPE).clamp(-1.0, 1.0)


def make_measurements(
    x_unit: torch.Tensor,
    m: int,
    model: str,
    sigma: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, n = x_unit.shape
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
    from PIL import Image

    imgs = images[:max_images].detach().cpu().clamp(-1, 1)
    imgs = ((imgs + 1) * 127.5).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    cols = int(np.ceil(np.sqrt(len(imgs))))
    rows = int(np.ceil(len(imgs) / cols))
    canvas = np.zeros((rows * 32, cols * 32, 3), dtype=np.uint8)
    for idx, img in enumerate(imgs):
        r, c = divmod(idx, cols)
        canvas[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = img
    Image.fromarray(canvas, mode="RGB").resize((cols * 96, rows * 96), Image.Resampling.NEAREST).save(path)
