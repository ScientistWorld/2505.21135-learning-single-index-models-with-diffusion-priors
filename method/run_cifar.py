from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.cifar10_sim import (
    backproject,
    flatten_unit,
    load_test_images,
    make_measurements,
    save_image_grid,
)
from method.diffusers_sim import DiffusersPrior, sim_dmis_diffusers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/cifar")
    parser.add_argument("--data-dir", default="data/downloads/cifar-10")
    parser.add_argument("--model-dir", default="data/downloads/ddpm-cifar10-32")
    parser.add_argument("--test-count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--m", type=int, default=500)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--inversion-steps", type=int, default=100)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--cs", type=float, default=55.0)
    parser.add_argument("--cs-prime", type=float, default=55.0)
    parser.add_argument("--one-bit-cs-prime", type=float, default=None)
    parser.add_argument("--cubic-cs-prime", type=float, default=10.0)
    parser.add_argument("--measurements", nargs="+", choices=("one_bit", "cubic"), default=["one_bit", "cubic"])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _run_measurement(
    prior: DiffusersPrior,
    x: torch.Tensor,
    measurement: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor | int]:
    outputs: dict[str, list[torch.Tensor] | int] = {"m": args.m, "backprojection": [], "SIM-DMIS": []}
    for start in range(0, x.shape[0], args.batch_size):
        xb = x[start : start + args.batch_size].to(device)
        # The SIM model identifies only the signal direction; measurements use
        # the unit-sphere representation from the paper's theory. The diffusion
        # output itself is not post-hoc renormalized.
        x_unit = flatten_unit(xb)
        a, y = make_measurements(
            x_unit,
            m=args.m,
            model=measurement,
            sigma=args.sigma,
            seed=args.seed + start + (101 if measurement == "one_bit" else 211),
        )
        proxy = backproject(a, y)
        proxy_unit = proxy / proxy.norm(dim=1, keepdim=True).clamp_min(1e-8)
        if measurement == "cubic":
            cs_prime = args.cubic_cs_prime
        else:
            cs_prime = args.one_bit_cs_prime if args.one_bit_cs_prime is not None else args.cs_prime
        dmis = sim_dmis_diffusers(prior, proxy, args.m, args.inversion_steps, args.sampling_steps, args.cs, cs_prime)
        dmis_eval = ((dmis.reshape(-1, 3, 32, 32) + 1.0) / 2.0).clamp(0.0, 1.0)
        cast_outputs = outputs  # helps static readers; all non-m entries are lists.
        cast_outputs["backprojection"].append(proxy_unit.reshape(-1, 3, 32, 32).clamp(0.0, 1.0).cpu())  # type: ignore[index, union-attr]
        cast_outputs["SIM-DMIS"].append(dmis_eval.cpu())  # type: ignore[index, union-attr]
    return {k: (v if isinstance(v, int) else torch.cat(v, dim=0)) for k, v in outputs.items()}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior = DiffusersPrior.from_local(args.model_dir, device)

    x = load_test_images(args.data_dir, count=args.test_count, seed=args.seed)
    torch.save(x.cpu(), out / "targets.pt")
    save_image_grid(out / "targets.png", x.cpu())
    manifest = {
        "dataset": "cifar10_32x32_pretrained_ddpm",
        "data_range": 1.0,
        "measurement_domain": "[0, 1]",
        "test_count": args.test_count,
        "m": args.m,
        "sigma": args.sigma,
        "dms_steps": args.steps,
        "inversion_steps": args.inversion_steps,
        "sampling_steps": args.sampling_steps,
        "cs": args.cs,
        "cs_prime": args.cs_prime,
        "one_bit_cs_prime": args.one_bit_cs_prime if args.one_bit_cs_prime is not None else args.cs_prime,
        "cubic_cs_prime": args.cubic_cs_prime,
        "seed": args.seed,
        "experiments": {},
    }
    for measurement in args.measurements:
        rec = _run_measurement(prior, x, measurement, args, device)
        exp_dir = out / measurement
        exp_dir.mkdir(exist_ok=True)
        manifest["experiments"][measurement] = {"m": int(rec["m"])}
        for name, tensor in rec.items():
            if name == "m":
                continue
            torch.save(tensor.cpu(), exp_dir / f"{name}.pt")
            save_image_grid(exp_dir / f"{name}.png", tensor.cpu())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
