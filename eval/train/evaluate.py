"""Visible train-split evaluation: ``bash scripts/evaluate_train.sh`` (no arguments).

Scores every solver in ``solvers/`` (one file per method, see harness.py) plus
the evaluator-owned ``backprojection`` baseline on every experiment, and writes
``scoring/scores_train.json``. The evaluator builds the images, the sensing
matrices and the noisy measurements itself; a solver only receives (A, y).

Fail-closed rules:
- The scores file is deleted before anything else runs.
- Every solver starts with the worst value of every metric in every
  experiment; only a successful, in-budget run replaces them.
- A crash, a wrong shape, a non-finite output, exceeding the NFE budget or
  tampering with the prior leaves that experiment at the worst values.
- Changing the protected test directory while method code runs leaves the
  method at the worst values in every experiment.
- If the data or the prior cannot be verified, every entry stays at the worst
  values.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import torch

from . import harness as H
from . import metrics as M
from . import problems as P

BASELINE = "backprojection"


def _worst(exp: P.Experiment) -> dict[str, float]:
    return {"psnr": M.WORST["psnr"], "ssim": M.WORST["ssim"], "lpips": M.WORST["lpips"], "nfe": float(exp.nfe_budget)}


def _task(exp: P.Experiment) -> dict:
    return {
        "experiment": exp.name,
        "link": exp.link,
        "m": exp.m,
        "n": P.N_PIXELS,
        "sigma": exp.sigma,
        "nfe_budget": exp.nfe_budget,
        "image_shape": P.IMAGE_SHAPE,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solvers-dir", default="solvers")
    parser.add_argument("--scores", default=f"scoring/scores_{P.SLICE}.json")
    parser.add_argument("--limit", type=int, default=None, help="debug only: score the first N instances per experiment")
    parser.add_argument("--per-image", default=None, help="optional path for per-image metric tensors (analysis)")
    return parser.parse_args()


def _set_determinism() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main() -> int:
    args = parse_args()
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    if scores_path.exists():
        scores_path.unlink()

    specs = [(name, path) for name, path in H.discover_solvers(Path(args.solvers_dir)) if name != BASELINE]
    names = [BASELINE] + [name for name, _ in specs]
    results = {exp.name: {name: _worst(exp) for name in names} for exp in P.EXPERIMENTS}
    sizes = {exp.name: P.num_instances(args.limit) for exp in P.EXPERIMENTS}
    errors: dict[str, dict[str, str]] = {}
    diagnostics: dict[str, object] = {"errors": errors, "limit": args.limit}
    per_image: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    def fail(name: str, where: str, message: str) -> None:
        errors.setdefault(name, {})[where] = message
        print(f"[{P.SLICE}] FAILED {name} / {where}:\n{message}", flush=True)

    disqualified: set[str] = set()

    def disqualify(name: str, where: str, message: str) -> None:
        # Tampering with the protected test data fails the method everywhere.
        disqualified.add(name)
        fail(name, where, "DISQUALIFIED: " + message)

    try:
        _set_determinism()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        P.check_data()
        H.load_prior(device)
        lpips = M.AlexLPIPS().load().to(device)
        H.install_nfe_counter()
        total_instances = sum(sizes.values())

        solvers: dict[str, object] = {}
        import_nfe: dict[str, float] = {}
        for name, path in specs:
            with H.Protected(P.PROTECTED_DIR, P.PROTECT_WHILE_SOLVING) as guard:
                diagnostics["protection"] = guard.state
                try:
                    with H.Counting() as counter:
                        solvers[name] = H.load_solver(path)
                except Exception:
                    fail(name, "import", traceback.format_exc(limit=12))
            import_nfe[name] = counter.used / total_instances
            H.repair_prior(device)
            if guard.tampered:
                disqualify(name, "import", guard.tampered)

        for exp in P.EXPERIMENTS:
            problem = P.prepare(exp, args.limit)
            task = _task(exp)
            outputs: dict[str, torch.Tensor] = {}
            nfe: dict[str, float] = {}
            base = []
            for start in range(0, problem.size, P.BATCH_SIZE):
                stop = min(problem.size, start + P.BATCH_SIZE)
                A = P.sensing_matrices(problem, start, stop).to(device)
                base.append(H.backprojection_baseline(A, problem.y[start:stop].to(device)).cpu())
                del A
            outputs[BASELINE] = torch.cat(base)
            nfe[BASELINE] = 0.0
            for name, fn in solvers.items():
                if name in disqualified:
                    continue
                with H.Protected(P.PROTECTED_DIR, P.PROTECT_WHILE_SOLVING) as guard:
                    run = H.run_solver(
                        fn,
                        H.fresh_prior(device),
                        problem,
                        task,
                        P.sensing_matrices,
                        P.BATCH_SIZE,
                        device,
                        import_nfe=import_nfe.get(name, 0.0),
                    )
                H.repair_prior(device)
                if guard.tampered:
                    disqualify(name, exp.name, guard.tampered)
                    continue
                if run["error"] is not None:
                    fail(name, exp.name, run["error"])
                    continue
                outputs[name] = run["images"]
                nfe[name] = run["nfe"]
                print(f"[{P.SLICE}] {exp.name} {name}: ran, nfe={run['nfe']:.2f}", flush=True)
            del problem

            targets = P.build_targets(exp, args.limit)
            per_image[exp.name] = {}
            for name, images in outputs.items():
                if name in disqualified:
                    continue
                vals = M.score(lpips, images, targets, device)
                per_image[exp.name][name] = vals
                results[exp.name][name] = {
                    "psnr": float(vals["psnr"].mean()),
                    "ssim": float(vals["ssim"].mean()),
                    "lpips": float(vals["lpips"].mean()),
                    "nfe": float(nfe[name]),
                }
            targets.zero_()
            del targets, outputs
    except Exception:
        diagnostics["fatal"] = traceback.format_exc(limit=12)
        print(f"[{P.SLICE}] FATAL: every entry keeps its worst value\n{diagnostics['fatal']}", flush=True)
        per_image = {}

    for name in disqualified:
        for exp in P.EXPERIMENTS:
            results[exp.name][name] = _worst(exp)
            per_image.get(exp.name, {}).pop(name, None)

    scores = {
        "slice": P.SLICE,
        "experiments": {
            exp.name: {
                "num_instances": sizes[exp.name],
                "nfe_budget": exp.nfe_budget,
                "results": results[exp.name],
            }
            for exp in P.EXPERIMENTS
        },
        "_diagnostics": diagnostics,
    }
    scores_path.write_text(json.dumps(scores, indent=2))
    if args.per_image and per_image:
        Path(args.per_image).parent.mkdir(parents=True, exist_ok=True)
        torch.save(per_image, args.per_image)

    for exp in P.EXPERIMENTS:
        print(f"[{P.SLICE}] {exp.name} ({sizes[exp.name]} instances)")
        for name, vals in results[exp.name].items():
            print(
                f"    {name:<40s} psnr={vals['psnr']:7.3f} ssim={vals['ssim']:6.3f} "
                f"lpips={vals['lpips']:6.3f} nfe={vals['nfe']:7.2f}"
            )
    print(f"[{P.SLICE}] wrote {scores_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
