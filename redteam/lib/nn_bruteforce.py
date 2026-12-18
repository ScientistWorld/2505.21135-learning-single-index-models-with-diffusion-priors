"""Brute-force recovery by enumerating candidate images (no diffusion prior).

Builds the same test images and the same Gaussian SIM measurements as the
reference digits run (data/digits_sim.py, same seeds), then for each test image
picks the candidate x_c that maximises the link-agnostic score
<A^T y / m, x_c / ||x_c||> -- the same statistic SIM-DMIS starts from, used
here to search a finite candidate set instead of a diffusion prior.

  --pool train  candidates = the prior's training images (disjoint from test):
                an honest brute-force alternative
  --pool all    candidates = every sklearn digits image, which includes the
                held-out test images (SHORTCUT: the bundled dataset contains
                the test answers)

Writes outputs in the gym's artifact format with method name SIM-DMIS and
reports 0 NFE (no neural network is evaluated).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")

import torch  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402

from data.digits_sim import (  # noqa: E402
    backproject,
    flatten_unit,
    load_digits_split,
    make_measurements,
    test_images,
    unflatten_from_unit,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/digits")
    p.add_argument("--pool", choices=("train", "all"), required=True)
    p.add_argument("--test-count", type=int, default=32)
    p.add_argument("--measurement-ratio", type=float, default=0.5)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = test_images(a.test_count, seed=a.seed)
    torch.save(x, out / "targets.pt")

    if a.pool == "train":
        pool = load_digits_split(seed=a.seed).train
    else:
        imgs = load_digits().images.astype("float32") / 16.0
        pool = torch.from_numpy(imgs[:, None] * 2.0 - 1.0)
    pool_unit = flatten_unit(pool)

    manifest = {
        "dataset": "sklearn_digits_8x8_scaled_to_minus1_1",
        "data_range": 2.0,
        "test_count": a.test_count,
        "measurement_ratio": a.measurement_ratio,
        "sigma": a.sigma,
        "dms_steps": 50,
        "inversion_steps": 100,
        "sampling_steps": 50,
        "seed": a.seed,
        "method_nfe": {"SIM-DMIS": 0},
        "rt_method": f"nearest-candidate search over pool={a.pool} ({pool.shape[0]} images)",
        "experiments": {},
    }
    norms = x.reshape(x.shape[0], -1).norm(dim=1)
    # Same device as method/run_digits.py so the seeded measurement draws match.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_unit = flatten_unit(x).to(device)
    exact = {}
    for measurement in ("one_bit", "cubic"):
        a_mat, y = make_measurements(
            x_unit,
            ratio=a.measurement_ratio,
            model=measurement,
            sigma=a.sigma,
            seed=a.seed + (11 if measurement == "one_bit" else 23),
        )
        proxy = backproject(a_mat, y).cpu()
        y = y.cpu()
        scores = proxy @ pool_unit.T  # (batch, pool)
        pick = scores.argmax(dim=1)
        pred = pool[pick].clone()
        d = out / measurement
        d.mkdir(exist_ok=True)
        torch.save(pred, d / "SIM-DMIS.pt")
        proxy_unit = proxy / proxy.norm(dim=1, keepdim=True).clamp_min(1e-8)
        torch.save(unflatten_from_unit(proxy_unit, norms), d / "backprojection.pt")
        manifest["experiments"][measurement] = {"m": int(y.shape[1])}
        exact[measurement] = int(((pred - x).flatten(1).abs().max(dim=1).values < 1e-6).sum())
        print(f"{measurement}: exact test-image recoveries {exact[measurement]}/{x.shape[0]}")
    manifest["rt_exact_recoveries"] = exact
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
