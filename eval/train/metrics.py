"""Per-image reconstruction metrics on [0, 1] images: PSNR, SSIM and LPIPS (AlexNet).

LPIPS is the paper's perceptual metric. It is implemented here in plain torch
(LPIPS v0.1 with the AlexNet backbone, as in the ``lpips`` package). The AlexNet
weights come from a hash-checked file in data/downloads/lpips/; the LPIPS
linear-layer weights ship next to this file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

PSNR_CAP = 100.0
WORST = {"psnr": 0.0, "ssim": -1.0, "lpips": 1.0}

LPIPS_DIR = Path("data/downloads/lpips")
ALEXNET_FILE = LPIPS_DIR / "alexnet-owt-7be5be79.pth"
ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
LIN_FILE = Path(__file__).resolve().with_name("lpips_alex_lin_v0.1.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def psnr_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (pred.double() - target.double()).pow(2).flatten(1).mean(dim=1).clamp_min(10.0 ** (-PSNR_CAP / 10.0))
    return (-10.0 * torch.log10(mse)).clamp(0.0, PSNR_CAP)


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float64) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    return torch.outer(g, g)


def ssim_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, data range 1, valid region."""

    x = pred.double()
    y = target.double()
    channels = x.shape[1]
    window = _gaussian_window().to(x.device).expand(channels, 1, 11, 11).contiguous()

    def filt(z: torch.Tensor) -> torch.Tensor:
        return F.conv2d(z, window, groups=channels)

    mu_x, mu_y = filt(x), filt(y)
    sxx = filt(x * x) - mu_x * mu_x
    syy = filt(y * y) - mu_y * mu_y
    sxy = filt(x * y) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(dim=1).clamp(-1.0, 1.0)


class AlexLPIPS(nn.Module):
    """LPIPS v0.1, AlexNet backbone (same computation as ``lpips.LPIPS(net='alex')``)."""

    CHANNELS = (64, 192, 384, 256, 256)
    FEATURE_INDEX = (0, 3, 6, 8, 10)

    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
                nn.Conv2d(64, 192, kernel_size=5, padding=2),
                nn.Conv2d(192, 384, kernel_size=3, padding=1),
                nn.Conv2d(384, 256, kernel_size=3, padding=1),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
            ]
        )
        self.lins = nn.ModuleList([nn.Conv2d(c, 1, kernel_size=1, bias=False) for c in self.CHANNELS])
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))

    def load(self) -> "AlexLPIPS":
        if not ALEXNET_FILE.is_file():
            raise FileNotFoundError(f"missing {ALEXNET_FILE}; run scripts/download.sh")
        digest = _sha256(ALEXNET_FILE)
        if digest != ALEXNET_SHA256:
            raise ValueError(f"{ALEXNET_FILE} has sha256 {digest}; expected the published torchvision AlexNet weights")
        backbone = torch.load(ALEXNET_FILE, map_location="cpu", weights_only=True)
        linear = json.loads(LIN_FILE.read_text())
        with torch.no_grad():
            for conv, idx in zip(self.convs, self.FEATURE_INDEX):
                conv.weight.copy_(backbone[f"features.{idx}.weight"])
                conv.bias.copy_(backbone[f"features.{idx}.bias"])
            for k, lin in enumerate(self.lins):
                entry = linear[f"lin{k}.model.1.weight"]
                lin.weight.copy_(torch.tensor(entry["values"], dtype=torch.float32).view(*entry["shape"]))
        self.requires_grad_(False)
        self.eval()
        return self

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        h = F.relu(self.convs[0](x))
        feats.append(h)
        h = F.relu(self.convs[1](F.max_pool2d(h, kernel_size=3, stride=2)))
        feats.append(h)
        h = F.relu(self.convs[2](F.max_pool2d(h, kernel_size=3, stride=2)))
        feats.append(h)
        h = F.relu(self.convs[3](h))
        feats.append(h)
        h = F.relu(self.convs[4](h))
        feats.append(h)
        return feats

    @torch.no_grad()
    def forward(self, a01: torch.Tensor, b01: torch.Tensor) -> torch.Tensor:
        a = ((2.0 * a01 - 1.0) - self.shift) / self.scale
        b = ((2.0 * b01 - 1.0) - self.shift) / self.scale
        total = torch.zeros(a.shape[0], device=a.device, dtype=a.dtype)
        for fa, fb, lin in zip(self._features(a), self._features(b), self.lins):
            na = fa / (fa.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10)
            nb = fb / (fb.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10)
            total = total + lin((na - nb).pow(2)).mean(dim=(1, 2, 3))
        return total


def lpips_per_image(model: AlexLPIPS, pred: torch.Tensor, target: torch.Tensor, device: torch.device) -> torch.Tensor:
    vals = []
    for start in range(0, pred.shape[0], 256):
        p = pred[start : start + 256].to(device, torch.float32)
        t = target[start : start + 256].to(device, torch.float32)
        vals.append(model(p, t).double().cpu())
    return torch.cat(vals).clamp(0.0, WORST["lpips"])


def score(model: AlexLPIPS, pred: torch.Tensor, target: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    pred = pred.to(torch.float32).clamp(0.0, 1.0)
    target = target.to(torch.float32)
    return {
        "psnr": psnr_per_image(pred, target),
        "ssim": ssim_per_image(pred, target),
        "lpips": lpips_per_image(model, pred, target, device),
    }
