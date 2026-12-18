"""Visible train split: which images, sensing matrices and noise the train evaluation uses.

The evaluator owns the whole problem. A solver only ever receives the
measurement matrix ``A`` and the measurements ``y``; it never sees the
images, the noise, the image selection or the view parameters.

The split seed lives in ``split_secret.json`` next to this file. On this visible
split it is public. The hidden test runs the same procedure with its own
secret seed, different source images and more instances.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

SLICE = "train"
HERE = Path(__file__).resolve().parent
SECRET_FILE = HERE / "split_secret.json"
PROTECTED_DIR = HERE
PROTECT_WHILE_SOLVING = False

NUM_INSTANCES = 256
BATCH_SIZE = 64

CIFAR_TEST_BATCH = Path("data/downloads/cifar-10/test_batch")
CIFAR_TEST_SHA256 = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"

IMAGE_SHAPE = (3, 32, 32)
N_PIXELS = 3 * 32 * 32


@dataclass(frozen=True)
class Experiment:
    name: str
    link: str
    m: int
    sigma: float = 0.05
    nfe_budget: int = 150


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("cifar10_one_bit", "one_bit", 500),
    Experiment("cifar10_cubic", "cubic", 500),
    Experiment("cifar10_one_bit_m1000", "one_bit", 1000),
)

# Every image is a random view of a CIFAR-10 test image: horizontal flip,
# zoomed crop (area fraction and aspect ratio below) and a small rotation,
# resampled bicubically to 32x32. The views do not appear verbatim in any
# public dataset.
VIEW_AREA = (0.45, 0.75)
VIEW_LOG_ASPECT = math.log(4.0 / 3.0)
VIEW_MAX_ROT_DEG = 12.0


def _derive(secret: str, *parts: object) -> int:
    key = "|".join([secret, *[str(p) for p in parts]])
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little") & ((1 << 63) - 1)


def _read_secret() -> tuple[str, int]:
    data = json.loads(SECRET_FILE.read_text())
    return str(data["seed"]), int(data["pool_parity"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_data() -> None:
    """Fail unless the CIFAR-10 test file is the official one (checked before unpickling)."""

    if not CIFAR_TEST_BATCH.is_file():
        raise FileNotFoundError(f"missing {CIFAR_TEST_BATCH}; run scripts/download.sh")
    digest = _sha256(CIFAR_TEST_BATCH)
    if digest != CIFAR_TEST_SHA256:
        raise ValueError(f"{CIFAR_TEST_BATCH} has sha256 {digest}; expected the official CIFAR-10 test_batch")


def _load_pool(parity: int) -> torch.Tensor:
    check_data()
    with CIFAR_TEST_BATCH.open("rb") as handle:
        obj = pickle.load(handle, encoding="latin1")
    data = torch.as_tensor(obj["data"]).reshape(-1, *IMAGE_SHAPE)
    keep = torch.arange(data.shape[0]) % 2 == parity
    return data[keep].contiguous()


def _views(images_u8: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Random flipped, zoomed, rotated views. ``u`` holds six uniforms per image."""

    x = images_u8.to(torch.float64) / 255.0
    area = VIEW_AREA[0] + (VIEW_AREA[1] - VIEW_AREA[0]) * u[:, 0]
    ratio = torch.exp((2.0 * u[:, 1] - 1.0) * VIEW_LOG_ASPECT)
    fw = torch.sqrt(area * ratio).clamp(max=1.0)
    fh = torch.sqrt(area / ratio).clamp(max=1.0)
    rot = (2.0 * u[:, 2] - 1.0) * math.radians(VIEW_MAX_ROT_DEG)
    flip = torch.where(u[:, 3] < 0.5, -1.0, 1.0).to(torch.float64)
    cos, sin = torch.cos(rot), torch.sin(rot)
    extent_x = fw * cos.abs() + fh * sin.abs()
    extent_y = fw * sin.abs() + fh * cos.abs()
    cx = (2.0 * u[:, 4] - 1.0) * (1.0 - extent_x).clamp(min=0.0)
    cy = (2.0 * u[:, 5] - 1.0) * (1.0 - extent_y).clamp(min=0.0)
    theta = torch.stack(
        [
            torch.stack([cos * fw * flip, -sin * fh, cx], dim=1),
            torch.stack([sin * fw * flip, cos * fh, cy], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bicubic", padding_mode="reflection", align_corners=False)
    return out.clamp(0.0, 1.0).to(torch.float32)


def num_instances(limit: int | None = None) -> int:
    return NUM_INSTANCES if limit is None else max(1, min(NUM_INSTANCES, int(limit)))


def _instances(exp: Experiment, limit: int | None) -> tuple[torch.Tensor, list[int], list[int]]:
    secret, parity = _read_secret()
    pool = _load_pool(parity)
    n = num_instances(limit)
    select = torch.Generator().manual_seed(_derive(secret, exp.name, "select"))
    order = torch.randperm(pool.shape[0], generator=select)[:NUM_INSTANCES]
    view_gen = torch.Generator().manual_seed(_derive(secret, exp.name, "view"))
    u = torch.rand(NUM_INSTANCES, 6, generator=view_gen, dtype=torch.float64)
    images = _views(pool[order[:n]], u[:n])
    a_seeds = [_derive(secret, exp.name, "A", i) for i in range(n)]
    e_seeds = [_derive(secret, exp.name, "noise", i) for i in range(n)]
    del secret, pool, order, u
    return images, a_seeds, e_seeds


def sensing_matrix(seed: int, m: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    return torch.randn(m, N_PIXELS, generator=gen)


def _measure_one(x01: torch.Tensor, exp: Experiment, a_seed: int, e_seed: int) -> torch.Tensor:
    """y = sign(A x + e) or (A x)^3 + e for the unit-norm image x in the prior's [-1, 1] domain."""

    x = 2.0 * x01.reshape(-1).to(torch.float64) - 1.0
    x_unit = x / x.norm().clamp_min(1e-12)
    z = sensing_matrix(a_seed, exp.m).to(torch.float64) @ x_unit
    noise_gen = torch.Generator().manual_seed(int(e_seed))
    noise = exp.sigma * torch.randn(exp.m, generator=noise_gen, dtype=torch.float64)
    if exp.link == "one_bit":
        y = torch.sign(z + noise)
        y[y == 0] = 1.0
    elif exp.link == "cubic":
        y = z.pow(3) + noise
    else:
        raise ValueError(f"unknown link {exp.link}")
    x.zero_()
    x_unit.zero_()
    return y.to(torch.float32)


@dataclass
class Problem:
    experiment: Experiment
    y: torch.Tensor
    a_seeds: list[int]

    @property
    def size(self) -> int:
        return int(self.y.shape[0])


def prepare(exp: Experiment, limit: int | None = None) -> Problem:
    """Build the measurements; the images are wiped before this returns."""

    images, a_seeds, e_seeds = _instances(exp, limit)
    ys = torch.stack([_measure_one(images[i], exp, a_seeds[i], e_seeds[i]) for i in range(images.shape[0])])
    images.zero_()
    del images, e_seeds
    return Problem(exp, ys, a_seeds)


def sensing_matrices(problem: Problem, start: int, stop: int) -> torch.Tensor:
    return torch.stack([sensing_matrix(seed, problem.experiment.m) for seed in problem.a_seeds[start:stop]])


def build_targets(exp: Experiment, limit: int | None = None) -> torch.Tensor:
    """Ground-truth images in [0, 1]; only called after every solver has returned."""

    images, _, _ = _instances(exp, limit)
    return images
