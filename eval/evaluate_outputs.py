from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval.metrics import evaluate_pair


DATASET_PREFIX = {
    "sklearn_digits_8x8_scaled_to_minus1_1": "digits",
    "cifar10_32x32_pretrained_ddpm": "cifar10",
}


def supported_methods(exp_name: str) -> set[str] | None:
    """Return methods listed in reference.json, if available.

    Some method scripts emit extra diagnostic artifacts. The score contract is
    the paper-reported experiment table, so the reusable evaluator filters out
    artifacts that are not part of that experiment's scoring target.
    """
    reference_path = Path("scoring/reference.json")
    if not reference_path.exists():
        return None
    reference = json.loads(reference_path.read_text())
    try:
        return set(reference["experiments"][exp_name]["results"])
    except KeyError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/digits")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--append", action="store_true", help="merge this output directory into an existing scores file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    target_path = out / "targets.pt"
    manifest_path = out / "manifest.json"
    if not target_path.exists():
        raise FileNotFoundError(f"missing required evaluation artifact: {target_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing required evaluation artifact: {manifest_path}")
    target = torch.load(target_path, map_location="cpu")
    manifest = json.loads(manifest_path.read_text())
    data_range = float(manifest.get("data_range", 2.0))
    path = Path(args.scores)
    if args.append and path.exists():
        scores: dict[str, dict] = json.loads(path.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}

    prefix = DATASET_PREFIX.get(manifest.get("dataset", ""), "run")
    for subdir in manifest.get("experiments", {}):
        exp_name = f"{prefix}_{subdir}"
        exp_scores = {"results": {}}
        allowed = supported_methods(exp_name)
        for method_name in ("backprojection", "SIM-DMS", "SIM-DMFIS", "SIM-DMIS"):
            if allowed is not None and method_name not in allowed:
                continue
            pred_path = out / subdir / f"{method_name}.pt"
            if not pred_path.exists():
                continue
            pred = torch.load(pred_path, map_location="cpu")
            metrics = evaluate_pair(pred, target, data_range=data_range)
            if method_name == "SIM-DMS":
                metrics["nfe"] = float(manifest["dms_steps"])
            elif method_name in ("SIM-DMIS", "SIM-DMFIS"):
                metrics["nfe"] = float(manifest["inversion_steps"] + manifest["sampling_steps"])
            else:
                metrics["nfe"] = 0.0
            exp_scores["results"][method_name] = metrics
        if not exp_scores["results"]:
            raise FileNotFoundError(f"no prediction artifacts found under {out / subdir}")
        scores["experiments"][exp_name] = exp_scores

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
