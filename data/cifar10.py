"""CIFAR-10 python batches as uint8 tensors [N, 3, 32, 32] (public data for methods)."""

from __future__ import annotations

import pickle
from pathlib import Path

import torch

ROOT = Path("data/downloads/cifar-10")


def load_batches(split: str = "train", root: str | Path = ROOT) -> torch.Tensor:
    root = Path(root)
    files = [root / f"data_batch_{i}" for i in range(1, 6)] if split == "train" else [root / "test_batch"]
    chunks = []
    for path in files:
        with path.open("rb") as handle:
            obj = pickle.load(handle, encoding="latin1")
        chunks.append(torch.as_tensor(obj["data"]).reshape(-1, 3, 32, 32))
    return torch.cat(chunks)
