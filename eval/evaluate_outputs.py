from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval.metrics import evaluate_pair


EXPERIMENTS = {
    "digits_one_bit": "one_bit",
    "digits_cubic": "cubic",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/digits")
    parser.add_argument("--scores", default="scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    target = torch.load(out / "targets.pt", map_location="cpu")
    manifest = json.loads((out / "manifest.json").read_text())
    scores: dict[str, dict[str, dict[str, dict[str, float]]]] = {"experiments": {}}

    for exp_name, subdir in EXPERIMENTS.items():
        exp_scores = {"results": {}}
        for method_name in ("backprojection", "SIM-DMS", "SIM-DMFIS", "SIM-DMIS"):
            pred_path = out / subdir / f"{method_name}.pt"
            if not pred_path.exists():
                continue
            pred = torch.load(pred_path, map_location="cpu")
            metrics = evaluate_pair(pred, target)
            if method_name == "SIM-DMS":
                metrics["nfe"] = float(manifest["dms_steps"])
            elif method_name in ("SIM-DMIS", "SIM-DMFIS"):
                metrics["nfe"] = float(manifest["inversion_steps"] + manifest["sampling_steps"])
            else:
                metrics["nfe"] = 0.0
            exp_scores["results"][method_name] = metrics
        scores["experiments"][exp_name] = exp_scores

    path = Path(args.scores)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
