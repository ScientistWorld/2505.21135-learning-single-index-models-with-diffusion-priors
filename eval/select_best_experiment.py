from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-scores", default="scoring/scores.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--report", default="scoring/sweep_report.json")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--metric", default="psnr")
    parser.add_argument("--direction", choices=("max", "min"), default="max")
    parser.add_argument("candidates", nargs="+")
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    base_path = Path(args.base_scores)
    merged = _load_json(base_path) if base_path.exists() else {"experiments": {}}
    candidates = []
    for candidate_path in [Path(p) for p in args.candidates]:
        data = _load_json(candidate_path)
        try:
            exp = data["experiments"][args.experiment]
            value = exp["results"][args.method][args.metric]
        except KeyError as exc:
            raise KeyError(f"{candidate_path} missing {args.experiment}/{args.method}/{args.metric}") from exc
        candidates.append({"path": str(candidate_path), "value": float(value), "experiment": exp})

    reverse = args.direction == "max"
    selected = sorted(candidates, key=lambda item: item["value"], reverse=reverse)[0]
    merged.setdefault("experiments", {})[args.experiment] = selected["experiment"]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2))

    report = {
        "experiment": args.experiment,
        "method": args.method,
        "metric": args.metric,
        "direction": args.direction,
        "selected": {"path": selected["path"], "value": selected["value"]},
        "candidates": [{"path": item["path"], "value": item["value"]} for item in candidates],
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
