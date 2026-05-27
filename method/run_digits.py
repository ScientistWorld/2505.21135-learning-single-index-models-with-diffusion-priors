from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.digits_sim import (
    backproject,
    flatten_unit,
    make_measurements,
    save_image_grid,
    test_images,
    train_loader,
    unflatten_from_unit,
)
from method.diffusion import VPSchedule, X0Predictor, sim_dmfis, sim_dmis, sim_dms, train_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/digits")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--test-count", type=int, default=32)
    parser.add_argument("--measurement-ratio", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=50, help="sampling steps for SIM-DMS and final sampling phase")
    parser.add_argument("--inversion-steps", type=int, default=None, help="partial/full inversion steps; defaults to 2*steps for 150 total NFEs when steps=50")
    parser.add_argument("--sampling-steps", type=int, default=None, help="sampling steps after inversion; defaults to steps")
    parser.add_argument("--cs", type=float, default=55.0)
    parser.add_argument("--cs-prime", type=float, default=55.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def reconstruct_all(
    model: X0Predictor,
    x: torch.Tensor,
    measurement: str,
    args: argparse.Namespace,
    schedule: VPSchedule,
) -> dict[str, torch.Tensor | int]:
    x_unit = flatten_unit(x)
    norms = x.reshape(x.shape[0], -1).norm(dim=1)
    a, y = make_measurements(
        x_unit,
        ratio=args.measurement_ratio,
        model=measurement,
        sigma=args.sigma,
        seed=args.seed + (11 if measurement == "one_bit" else 23),
    )
    proxy = backproject(a, y)
    m = y.shape[1]
    inversion_steps = args.inversion_steps if args.inversion_steps is not None else 2 * args.steps
    sampling_steps = args.sampling_steps if args.sampling_steps is not None else args.steps

    dmis = sim_dmis(
        model,
        proxy,
        m=m,
        schedule=schedule,
        inversion_steps=inversion_steps,
        sampling_steps=sampling_steps,
        cs=args.cs,
        cs_prime=args.cs_prime,
    )
    dms = sim_dms(
        model,
        proxy,
        m=m,
        schedule=schedule,
        steps=args.steps,
        cs=args.cs,
        cs_prime=args.cs_prime,
    )
    dmfis = sim_dmfis(
        model,
        proxy,
        schedule=schedule,
        steps=inversion_steps,
        sampling_steps=sampling_steps,
        cs_prime=args.cs_prime,
    )
    return {
        "m": m,
        "backprojection": unflatten_from_unit(proxy / proxy.norm(dim=1, keepdim=True).clamp_min(1e-8), norms),
        "SIM-DMIS": unflatten_from_unit(dmis / dmis.norm(dim=1, keepdim=True).clamp_min(1e-8), norms),
        "SIM-DMS": unflatten_from_unit(dms / dms.norm(dim=1, keepdim=True).clamp_min(1e-8), norms),
        "SIM-DMFIS": unflatten_from_unit(dmfis / dmfis.norm(dim=1, keepdim=True).clamp_min(1e-8), norms),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    schedule = VPSchedule()
    model = X0Predictor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = train_loader(args.batch_size, seed=args.seed)
    losses = []
    model.train()
    for epoch in range(args.epochs):
        epoch_losses = []
        for (batch,) in loader:
            # The SIM measurements identify only direction. Train the scaled
            # diffusion prior in that same unit-sphere representation.
            epoch_losses.append(train_step(model, flatten_unit(batch.to(device)), schedule, opt))
        losses.append(sum(epoch_losses) / len(epoch_losses))
        print(f"epoch={epoch + 1} loss={losses[-1]:.6f}", flush=True)

    model.eval()
    x = test_images(args.test_count, seed=args.seed).to(device)
    torch.save({"state_dict": model.state_dict(), "args": vars(args)}, out / "checkpoint.pt")
    torch.save(x.cpu(), out / "targets.pt")
    save_image_grid(out / "targets.png", x.cpu())

    manifest = {
        "dataset": "sklearn_digits_8x8_scaled_to_minus1_1",
        "data_range": 2.0,
        "test_count": args.test_count,
        "measurement_ratio": args.measurement_ratio,
        "sigma": args.sigma,
        "dms_steps": args.steps,
        "inversion_steps": args.inversion_steps if args.inversion_steps is not None else 2 * args.steps,
        "sampling_steps": args.sampling_steps if args.sampling_steps is not None else args.steps,
        "cs": args.cs,
        "cs_prime": args.cs_prime,
        "seed": args.seed,
        "train_losses": losses,
        "experiments": {},
    }
    for measurement in ("one_bit", "cubic"):
        rec = reconstruct_all(model, x, measurement, args, schedule)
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
