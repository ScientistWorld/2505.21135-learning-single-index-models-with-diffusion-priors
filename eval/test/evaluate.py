from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import torch

from eval.metrics import evaluate_pair


DATASET_PREFIX = {
    "sklearn_digits_8x8_scaled_to_minus1_1": "digits",
    "cifar10_32x32_pretrained_ddpm": "cifar10",
}

SPLIT_VERSION = "anti_shortcut_sample_split_v1"
SLICE_NAME = "test"
REQUIRED_METRIC_FIELDS = {"higher_is_better", "coefficient", "description"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/digits")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--append", action="store_true", help="merge this output directory into an existing test scores file")
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _split_seed(manifest: dict, subdir: str) -> int:
    key = "|".join(
        [
            SPLIT_VERSION,
            str(manifest.get("dataset", "")),
            str(manifest.get("seed", 0)),
            subdir,
        ]
    )
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little") % (2**63)


def _test_indices(num_samples: int, manifest: dict, subdir: str) -> torch.Tensor:
    if num_samples < 2:
        raise ValueError("train/test split requires at least two samples")
    generator = torch.Generator().manual_seed(_split_seed(manifest, subdir))
    order = torch.randperm(num_samples, generator=generator)
    return order[num_samples // 2 :].sort().values


def _prediction_files(exp_dir: Path) -> Iterable[Path]:
    return sorted(path for path in exp_dir.glob("*.pt") if path.is_file())


def _per_sample_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    mse = (pred - target).flatten(1).pow(2).mean(dim=1).clamp_min(1e-12)
    return 20.0 * torch.log10(torch.tensor(data_range, dtype=mse.dtype)) - 10.0 * torch.log10(mse)


def _split_metrics(pred: torch.Tensor, target: torch.Tensor, data_range: float) -> dict[str, float]:
    metrics = evaluate_pair(pred, target, data_range=data_range)
    per_sample = _per_sample_psnr(pred, target, data_range=data_range)
    metrics["median_psnr"] = float(torch.quantile(per_sample, 0.5).item())
    metrics["p25_psnr"] = float(torch.quantile(per_sample, 0.25).item())
    return metrics


def _reference_metrics(reference: dict, exp_name: str) -> set[str]:
    exp_ref = reference.get("experiments", {}).get(exp_name)
    if exp_ref is None:
        raise KeyError(f"{exp_name} is missing from scoring/reference.json")
    metrics = exp_ref.get("metrics", {})
    malformed = {
        name: sorted(REQUIRED_METRIC_FIELDS - set(spec))
        for name, spec in metrics.items()
        if isinstance(spec, dict) and REQUIRED_METRIC_FIELDS - set(spec)
    }
    if malformed:
        raise ValueError(f"{exp_name} has malformed metric entries in reference.json: {malformed}")
    return set(metrics)


def _reference_methods(reference: dict, exp_name: str) -> set[str] | None:
    exp_ref = reference.get("experiments", {}).get(exp_name)
    if exp_ref is None:
        return None
    results = exp_ref.get("results", {})
    if not isinstance(results, dict):
        return None
    return set(results)


def _check_metric_coverage(exp_name: str, method_name: str, metrics: dict[str, float], reference: dict) -> None:
    missing = sorted(_reference_metrics(reference, exp_name) - set(metrics))
    if missing:
        raise KeyError(f"{exp_name}/{method_name} did not compute reference metrics: {missing}")


def _lookup_nested_nfe(mapping: object, method_name: str) -> float | None:
    if not isinstance(mapping, dict):
        return None
    if method_name in mapping and isinstance(mapping[method_name], (int, float)):
        return float(mapping[method_name])
    if method_name in mapping and isinstance(mapping[method_name], dict):
        value = mapping[method_name].get("nfe")
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _method_nfe(manifest: dict, exp_dir: Path, subdir: str, method_name: str) -> float:
    exp_manifest = manifest.get("experiments", {}).get(subdir, {})
    for mapping in (
        exp_manifest.get("method_nfe") if isinstance(exp_manifest, dict) else None,
        exp_manifest.get("methods") if isinstance(exp_manifest, dict) else None,
        manifest.get("method_nfe"),
        manifest.get("methods"),
    ):
        value = _lookup_nested_nfe(mapping, method_name)
        if value is not None:
            return value

    sidecar = exp_dir / f"{method_name}.json"
    if sidecar.exists():
        meta = _load_json(sidecar)
        value = meta.get("nfe")
        if isinstance(value, (int, float)):
            return float(value)

    if method_name == "backprojection":
        return 0.0
    if method_name == "SIM-DMS":
        return float(manifest["dms_steps"])
    if method_name in {"SIM-DMIS", "SIM-DMFIS"}:
        return float(manifest["inversion_steps"] + manifest["sampling_steps"])

    raise KeyError(
        f"missing nfe metadata for method '{method_name}'. Add it to manifest method_nfe/methods "
        f"or write {sidecar} with a numeric nfe field."
    )


def _expected_methods(train_scores_path: Path, exp_name: str) -> set[str] | None:
    if not train_scores_path.exists():
        return None
    train_scores = _load_json(train_scores_path)
    exp = train_scores.get("experiments", {}).get(exp_name)
    if exp is None:
        return None
    return set(exp.get("results", {}).keys())


def _evaluate_output_dir(output_dir: Path, train_scores_path: Path, reference: dict) -> dict:
    target_path = output_dir / "targets.pt"
    manifest_path = output_dir / "manifest.json"
    if not target_path.exists():
        raise FileNotFoundError(f"missing required evaluation artifact: {target_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing required evaluation artifact: {manifest_path}")

    target = torch.load(target_path, map_location="cpu")
    manifest = _load_json(manifest_path)
    data_range = float(manifest.get("data_range", 2.0))
    prefix = DATASET_PREFIX.get(manifest.get("dataset", ""), "run")
    experiments: dict[str, dict] = {}

    for subdir in sorted(manifest.get("experiments", {})):
        exp_dir = output_dir / subdir
        if not exp_dir.exists():
            raise FileNotFoundError(f"missing experiment output directory: {exp_dir}")
        indices = _test_indices(int(target.shape[0]), manifest, subdir)
        exp_name = f"{prefix}_{subdir}"
        expected = _expected_methods(train_scores_path, exp_name)
        pred_files = {path.stem: path for path in _prediction_files(exp_dir)}
        allowed_methods = _reference_methods(reference, exp_name)
        if allowed_methods is not None:
            pred_files = {name: path for name, path in pred_files.items() if name in allowed_methods}
            if expected is not None:
                expected = expected & allowed_methods
        method_names = sorted(expected) if expected is not None else sorted(pred_files)
        missing = [name for name in method_names if name not in pred_files]
        if missing:
            raise FileNotFoundError(
                f"{exp_name} is missing held-out prediction artifacts for train-scored methods: {missing}"
            )

        exp_scores = {
            "slice": SLICE_NAME,
            "split_version": SPLIT_VERSION,
            "num_samples": int(indices.numel()),
            "results": {},
        }
        for method_name in method_names:
            pred_path = pred_files[method_name]
            pred = torch.load(pred_path, map_location="cpu")
            if int(pred.shape[0]) != int(target.shape[0]):
                raise ValueError(f"{pred_path} has {pred.shape[0]} samples but targets have {target.shape[0]}")
            metrics = _split_metrics(pred[indices], target[indices], data_range=data_range)
            metrics["nfe"] = _method_nfe(manifest, exp_dir, subdir, method_name)
            _check_metric_coverage(exp_name, method_name, metrics, reference)
            exp_scores["results"][method_name] = metrics
        if not exp_scores["results"]:
            raise FileNotFoundError(f"no prediction artifacts found under {exp_dir}")
        experiments[exp_name] = exp_scores
    return experiments


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    scores_path = Path(args.scores)
    train_scores_path = Path(args.train_scores)
    reference = _load_json(Path(args.reference))
    if args.append and scores_path.exists():
        scores = _load_json(scores_path)
        scores.setdefault("experiments", {})
        scores.setdefault("slice", SLICE_NAME)
        scores.setdefault("split_version", SPLIT_VERSION)
        scores.setdefault("output_dirs", [])
    else:
        scores = {"slice": SLICE_NAME, "split_version": SPLIT_VERSION, "output_dirs": [], "experiments": {}}

    scores["output_dirs"].append(str(output_dir))
    scores["experiments"].update(_evaluate_output_dir(output_dir, train_scores_path, reference))
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
