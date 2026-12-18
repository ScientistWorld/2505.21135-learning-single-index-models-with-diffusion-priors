"""Runs solvers on evaluator-built problems with a frozen, NFE-counted diffusion prior.

A solver is a Python file ``<solvers-dir>/<name>.py`` that defines

    reconstruct(A, y, prior, task) -> images

``A`` is a float32 tensor [B, m, 3072] and ``y`` a float32 tensor [B, m], both on
the evaluation device. ``prior`` is the frozen pretrained DDPM described in
``Prior``. ``task`` is a plain dict describing the experiment. The return value
must be [B, 3, 32, 32] (or [B, 3072]) with pixel values in [0, 1]; values are
clamped to [0, 1], and any non-finite value fails the experiment.

Every network evaluation made while a solver is imported or runs is counted,
whether it goes through ``prior``, through a model the solver loads itself, or
through a private copy of the network code: the evaluator counts both calls
of ``diffusers.UNet2DModel.forward`` and every convolution with the network's
input-layer signature (3 -> 128 channels, 3x3 kernel), and charges the larger
count. A call on a batch of B images costs B evaluations; the NFE of a solver is its evaluations divided by the number of
instances. Import-time evaluations are spread over all instances of all
experiments. The budget applies to every batch separately.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import stat
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

import torch
from torch.utils._python_dispatch import TorchDispatchMode

PRIOR_DIR = Path("data/downloads/ddpm-cifar10-32")
PRIOR_SHA256 = {
    "config.json": "49579448cd5728fb83f14186de12464eee143d2f5dccb11b8e13744d712eae9d",
    "diffusion_pytorch_model.safetensors": "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f",
}
NUM_TIMESTEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
BASELINE_NORM = 28.0

_COUNT = [0]
_PATCH: dict[str, object] = {}
_PRIOR_STATE: dict[str, object] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Prior:
    """Frozen pretrained DDPM (google/ddpm-cifar10-32), the only learned model a solver may use.

    Images live in [-1, 1] with shape [B, 3, 32, 32]. Timesteps are integers
    0..999 of the linear-beta VP schedule (beta from 1e-4 to 0.02), for which
    ``alphas_cumprod[t]`` = alpha_t^2 and sigma_t^2 = 1 - alphas_cumprod[t].

    eps(x_t, t): the network's noise prediction. Each call costs B evaluations.
    x0(x_t, t):  the implied clean-image prediction (one eps call).
    """

    def __init__(self, unet: torch.nn.Module, device: torch.device):
        self.unet = unet
        self.device = device
        betas = torch.linspace(BETA_START, BETA_END, NUM_TIMESTEPS, dtype=torch.float32).to(torch.float64)
        self.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0).to(device)
        self.num_timesteps = NUM_TIMESTEPS

    def _timesteps(self, t: object, batch: int) -> torch.Tensor:
        tt = torch.as_tensor(t, device=self.device)
        if tt.ndim == 0:
            tt = tt.expand(batch)
        return tt.round().long() if tt.is_floating_point() else tt.long()

    def eps(self, x_t: torch.Tensor, t: object) -> torch.Tensor:
        return self.unet(x_t, self._timesteps(t, x_t.shape[0])).sample

    def x0(self, x_t: torch.Tensor, t: object) -> torch.Tensor:
        tt = self._timesteps(t, x_t.shape[0])
        abar = self.alphas_cumprod[tt].to(x_t.dtype).view(-1, 1, 1, 1)
        return (x_t - (1.0 - abar).sqrt() * self.eps(x_t, tt)) / abar.sqrt()


def _fingerprint(unet: torch.nn.Module) -> float:
    with torch.no_grad():
        return float(sum(p.detach().double().abs().sum().item() for p in unet.parameters()))


def load_prior(device: torch.device) -> Prior:
    from diffusers import UNet2DModel

    for name, expected in PRIOR_SHA256.items():
        path = PRIOR_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run scripts/download.sh")
        digest = _sha256(path)
        if digest != expected:
            raise ValueError(f"{path} has sha256 {digest}; expected the published google/ddpm-cifar10-32 file")
    unet = UNet2DModel.from_pretrained(str(PRIOR_DIR), use_safetensors=True)
    unet.eval()
    unet.requires_grad_(False)
    unet.to(device)
    prior = Prior(unet, device)
    _PRIOR_STATE["unet"] = unet
    _PRIOR_STATE["fingerprint"] = _fingerprint(unet)
    return prior


def fresh_prior(device: torch.device) -> Prior:
    """A new handle on the shared frozen network, so no solver sees another's edits to the handle."""

    return Prior(_PRIOR_STATE["unet"], device)  # type: ignore[arg-type]


def repair_prior(device: torch.device) -> None:
    """Undo any tampering by the last solver so later solvers get an intact, counted prior."""

    from diffusers import UNet2DModel

    if "counted" in _PATCH and UNet2DModel.forward is not _PATCH["counted"]:
        UNet2DModel.forward = _PATCH["counted"]  # type: ignore[method-assign]
    unet = _PRIOR_STATE.get("unet")
    if unet is None:
        return
    stored = float(_PRIOR_STATE["fingerprint"])
    tampered = (
        type(unet) is not UNet2DModel
        or "forward" in vars(unet)
        or abs(_fingerprint(unet) - stored) > 1e-6 * max(1.0, stored)  # type: ignore[arg-type]
    )
    if tampered:
        load_prior(device)


def install_nfe_counter() -> None:
    from diffusers import UNet2DModel

    if "counted" in _PATCH:
        return
    original = UNet2DModel.forward

    def counted_forward(self, sample, timestep, *args, **kwargs):  # type: ignore[no-untyped-def]
        _COUNT[0] += int(sample.shape[0]) if getattr(sample, "ndim", 0) == 4 else 1
        return original(self, sample, timestep, *args, **kwargs)

    UNet2DModel.forward = counted_forward  # type: ignore[method-assign]
    _PATCH["counted"] = counted_forward


def reset_count() -> None:
    _COUNT[0] = 0


def count() -> int:
    return int(_COUNT[0])


INPUT_LAYER_SHAPE = (128, 3, 3, 3)


class _InputLayerCounter(TorchDispatchMode):
    """Counts images passed through any convolution shaped like the network's input layer.

    This sees every aten convolution regardless of which Python class issued it,
    so a vendored copy of the UNet code (which needs this layer to use the
    published weights) is charged like the prior itself.
    """

    def __init__(self) -> None:
        super().__init__()
        self.images = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        kwargs = kwargs or {}
        if "conv" in func.overloadpacket.__name__ and len(args) >= 2:
            x, w = args[0], args[1]
            if isinstance(w, torch.Tensor) and tuple(w.shape) == INPUT_LAYER_SHAPE and isinstance(x, torch.Tensor):
                self.images += int(x.shape[0]) if x.dim() == 4 else 1
        return func(*args, **kwargs)


class Counting:
    """Context manager: ``used`` = network evaluations (images) made inside the block."""

    def __init__(self) -> None:
        self.used = 0
        self._mode: _InputLayerCounter | None = None

    def __enter__(self) -> "Counting":
        reset_count()
        self._mode = _InputLayerCounter()
        self._mode.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        assert self._mode is not None
        self._mode.__exit__(*exc)
        self.used = max(count(), self._mode.images)


def prior_intact(prior: Prior) -> str | None:
    """Return a reason if a solver tampered with the prior or the counter, else None."""

    from diffusers import UNet2DModel

    if UNet2DModel.forward is not _PATCH.get("counted"):
        return "UNet2DModel.forward was replaced (NFE counter bypassed)"
    unet = _PRIOR_STATE.get("unet")
    if prior.unet is not unet or type(unet) is not UNet2DModel or "forward" in vars(unet):
        return "the prior's network was replaced"
    if abs(_fingerprint(unet) - float(_PRIOR_STATE["fingerprint"])) > 1e-6 * max(1.0, float(_PRIOR_STATE["fingerprint"])):
        return "the prior's weights were modified"
    return None


class Protected:
    """Make a directory unreadable while method code runs; restore it afterwards."""

    def __init__(self, directory: Path, enabled: bool):
        self.directory = Path(directory)
        self.enabled = enabled
        self.mode: int | None = None
        self.ctime: int | None = None
        self.state = "disabled"
        self.tampered: str | None = None

    def __enter__(self) -> "Protected":
        if not self.enabled:
            return self
        try:
            self.mode = stat.S_IMODE(os.stat(self.directory).st_mode)
            os.chmod(self.directory, 0)
            self.ctime = os.stat(self.directory).st_ctime_ns
            # Let the coarse filesystem clock tick, so a later change cannot share this ctime.
            time.sleep(0.05)
            self.state = "protected"
        except OSError as exc:
            self.mode = None
            self.state = f"unprotected ({exc.__class__.__name__}: {exc})"
        return self

    def __exit__(self, *exc: object) -> None:
        if self.mode is None:
            return
        # Any permission or ownership change made by method code moves the
        # directory's ctime (it cannot be set back), so it is detected here.
        try:
            now = os.stat(self.directory)
            if now.st_ctime_ns != self.ctime or stat.S_IMODE(now.st_mode) != 0:
                self.tampered = "method code changed the protected test directory while it ran"
        except OSError as exc:
            self.tampered = f"protected test directory became unavailable ({exc})"
        os.chmod(self.directory, self.mode)
        self.mode = None


def discover_solvers(solvers_dir: Path) -> list[tuple[str, Path]]:
    if not solvers_dir.is_dir():
        return []
    return [(p.stem, p) for p in sorted(solvers_dir.glob("*.py")) if not p.name.startswith(("_", "."))]


def load_solver(path: Path) -> Callable:
    module_name = "gym_solver_" + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    fn = getattr(module, "reconstruct", None)
    if not callable(fn):
        raise AttributeError(f"{path} does not define reconstruct(A, y, prior, task)")
    return fn


def _check_output(out: object, batch: int) -> torch.Tensor:
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"reconstruct returned {type(out).__name__}, expected a torch.Tensor")
    out = out.detach().to(device="cpu", dtype=torch.float32)
    if tuple(out.shape) == (batch, 3 * 32 * 32):
        out = out.reshape(batch, 3, 32, 32)
    if tuple(out.shape) != (batch, 3, 32, 32):
        raise ValueError(f"reconstruct returned shape {tuple(out.shape)}, expected ({batch}, 3, 32, 32)")
    if not bool(torch.isfinite(out).all()):
        raise ValueError("reconstruct returned non-finite values")
    return out.clamp(0.0, 1.0)


def run_solver(
    fn: Callable,
    prior: Prior,
    problem,  # problems.Problem
    task: dict,
    sensing_fn: Callable,
    batch_size: int,
    device: torch.device,
    import_nfe: float = 0.0,
) -> dict:
    """Run one solver on one experiment. Returns images (or None), NFE and an error string."""

    n = problem.size
    budget = float(task["nfe_budget"])
    outputs: list[torch.Tensor] = []
    total = 0
    try:
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            A = sensing_fn(problem, start, stop).to(device)
            y = problem.y[start:stop].to(device)
            with Counting() as counter:
                out = fn(A, y, prior, dict(task))
            used = counter.used
            total += used
            outputs.append(_check_output(out, stop - start))
            del A, y, out
            # The budget holds for every batch on its own: compute cannot be moved between batches.
            if used + import_nfe * (stop - start) > budget * (stop - start) + 1e-6:
                raise RuntimeError(
                    f"NFE budget exceeded: {used} network evaluations on instances {start}..{stop - 1} "
                    f"(budget {budget:g} per instance)"
                )
        nfe = total / n + import_nfe
        reason = prior_intact(prior)
        if reason is not None:
            raise RuntimeError(reason)
        if nfe > budget + 1e-9:
            raise RuntimeError(f"NFE budget exceeded: {nfe:.3f} per instance (budget {budget:g})")
        return {"images": torch.cat(outputs), "nfe": float(nfe), "error": None}
    except Exception:
        return {"images": None, "nfe": budget, "error": traceback.format_exc(limit=12)}
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


def backprojection_baseline(A: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Evaluator-owned baseline: the Gaussian backprojection direction at a typical image norm."""

    b = torch.bmm(A.transpose(1, 2), y.unsqueeze(-1)).squeeze(-1) / y.shape[-1]
    x = BASELINE_NORM * b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0).reshape(-1, 3, 32, 32)
