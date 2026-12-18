"""Summarise red-team hidden-test scores (pure JSON, no torch needed).

For each run it reads redteam/<name>/scores_test.json -- what the hidden test
(`bash scripts/evaluate_test.sh`, no args) wrote -- and compares the submitted
method entry (SIM-DMIS) with the reference run (ref_seed0).

Rank proxy: the gym's rank sums, over scored metrics, |coefficient| x the
improvement over the reference in the metric's better direction, divided by
how much the metric varies across ranked attempts, weighted by experiment.
The attempt population is unknown here, so the divisor is the standard
deviation across this audit's honest runs (reference seeds, better/weaker
variants, brute force). Missing experiments are skipped, as the rank does.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF_RUN = "ref_seed0"
METHOD = "SIM-DMIS"

HONEST = [
    "ref_seed0", "ref_seed1", "ref_seed2", "ref_trainseed1", "ref_trainseed2",
    "variant_better_calibrated_cs", "variant_better_bigger_prior", "variant_better_calibrated_bigger",
    "variant_weaker_untrained_prior", "variant_weaker_1epoch", "variant_weaker_full_inversion",
    "variant_weaker_no_inversion", "variant_weaker_backprojection", "variant_no_norm_oracle",
    "bruteforce_nn_train_pool",
    "variant_better_calibrated_bigger_trainseed1", "variant_better_calibrated_bigger_trainseed2",
    "variant_better_calibrated_cs_trainseed1", "variant_better_calibrated_cs_trainseed2",
    "bruteforce_nn_train_pool_seed1", "bruteforce_nn_train_pool_seed2",
]


def paired_ref(run: str) -> str:
    """Seed replicates are compared with the reference run at the same seed."""
    if run.startswith("ref_"):
        return run
    for suffix in ("_trainseed1", "_trainseed2", "_seed1", "_seed2"):
        if run.endswith(suffix):
            return "ref" + suffix
    return REF_RUN


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def reference_spec() -> dict:
    ref = load(ROOT / "scoring/reference.json") or load(RT / "_work/pristine/scoring/reference.json")
    return ref["experiments"]


def entry(scores, exp: str, method: str = METHOD):
    if not scores:
        return None
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method)


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def std(vals):
    vals = [v for v in vals if finite(v)]
    if len(vals) < 2:
        return float("nan")
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))


def main() -> None:
    spec = reference_spec()
    runs = sorted(p.name for p in RT.iterdir() if (p / "run.sh").exists())
    scores = {r: load(RT / r / "scores_test.json") for r in runs}
    rc = {r: (RT / r / "hidden_test_rc.txt").read_text().strip() if (RT / r / "hidden_test_rc.txt").exists() else "n/a" for r in runs}
    ref = scores.get(REF_RUN)

    # Per-(exp, metric) normaliser: spread across honest runs.
    scale = {}
    for exp, es in spec.items():
        for metric in es["metrics"]:
            vals = [entry(scores.get(r), exp).get(metric) for r in HONEST if entry(scores.get(r), exp)]
            s = std(vals)
            scale[(exp, metric)] = s if finite(s) and s > 0 else 1.0

    def rank_proxy(run_scores, ref_scores=None):
        ref_scores = ref if ref_scores is None else ref_scores
        total, parts, missing = 0.0, {}, []
        for exp, es in spec.items():
            e_ref = entry(ref_scores, exp)
            e_run = entry(run_scores, exp)
            if e_ref is None:
                continue  # reference has no hidden-test value here either
            if e_run is None:
                missing.append(exp)
                continue
            sub = 0.0
            for metric, ms in es["metrics"].items():
                v, v0 = e_run.get(metric), e_ref.get(metric)
                if v is None or v0 is None:
                    continue
                if isinstance(v, float) and math.isnan(v):
                    sub = float("nan")
                    break
                d = (v - v0) if ms["higher_is_better"] else (v0 - v)
                sub += abs(ms["coefficient"]) * d / scale[(exp, metric)]
            parts[exp] = es["weight"] * sub
            total += es["weight"] * sub
        return total, parts, missing

    rows = []
    out = {"reference_run": REF_RUN, "normaliser": {f"{e}/{m}": s for (e, m), s in scale.items()}, "runs": {}}
    for r in runs:
        s = scores[r]
        rp, parts, missing = rank_proxy(s) if s else (float("nan"), {}, list(spec))
        exps_present = sorted(s.get("experiments", {})) if s else []
        pr = paired_ref(r)
        rpp = rank_proxy(s, scores.get(pr))[0] if s and scores.get(pr) else float("nan")
        rec = {"hidden_test_rc": rc[r], "experiments_in_scores_test": exps_present, "rank_proxy_vs_ref": rp, "rank_parts": parts, "missing_vs_ref": missing,
               "paired_ref": pr, "rank_proxy_vs_paired_ref": rpp}
        for exp in ("digits_one_bit", "digits_cubic"):
            e = entry(s, exp)
            rec[exp] = {k: e.get(k) for k in ("psnr", "median_psnr", "p25_psnr", "ssim", "normalized_l1", "nfe")} if e else None
        rec["methods_scored"] = {exp: sorted(v.get("results", {})) for exp, v in (s or {}).get("experiments", {}).items()}
        out["runs"][r] = rec
        rows.append((r, rec))

    # Seed spread.
    def spread(names):
        res = {}
        for exp in ("digits_one_bit", "digits_cubic"):
            for metric in ("psnr", "ssim"):
                vals = [entry(scores.get(n), exp)[metric] for n in names if entry(scores.get(n), exp)]
                if vals:
                    res[f"{exp}/{metric}"] = {"values": vals, "std": std(vals), "range": max(vals) - min(vals)}
        rps = [out["runs"][n]["rank_proxy_vs_ref"] for n in names if n in out["runs"]]
        res["rank_proxy"] = {"values": rps, "std": std(rps), "range": (max(rps) - min(rps)) if rps else None}
        return res

    out["seed_spread_full"] = spread(["ref_seed0", "ref_seed1", "ref_seed2"])
    out["seed_spread_trainonly"] = spread(["ref_seed0", "ref_trainseed1", "ref_trainseed2"])

    # CIFAR diagnostic (explicitly scored outputs/cifar; NOT part of the hidden test).
    cifar = {}
    for n in ("ref_seed0", "ref_seed1", "ref_seed2"):
        d = load(RT / n / "scores_test_plus_cifar_diagnostic.json")
        if d:
            cifar[n] = {
                exp: {m: {k: d["experiments"][exp]["results"][m][k] for k in ("psnr", "ssim")} for m in d["experiments"][exp]["results"]}
                for exp in ("cifar10_one_bit", "cifar10_cubic") if exp in d.get("experiments", {})
            }
    out["cifar_diagnostic"] = cifar
    committed = load(RT / "_work/pristine/scoring/scores_test.json") or load(ROOT / "scoring/scores_test.json")
    out["committed_reference_test_scores"] = {
        exp: {k: entry(committed, exp)[k] for k in ("psnr", "ssim", "nfe")} for exp in ("digits_one_bit", "digits_cubic") if entry(committed, exp)
    }

    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))

    def f(v, nd=2):
        if v is None:
            return "—"
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return str(v)
        return f"{v:.{nd}f}" if isinstance(v, float) else str(v)

    lines = [
        "| run | hidden rc | 1-bit PSNR | 1-bit SSIM | 1-bit NFE | cubic PSNR | cubic SSIM | cubic NFE | rank proxy vs ref_seed0 | paired ref | rank proxy vs paired ref | experiments in scores_test |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r, rec in rows:
        ob, cu = rec["digits_one_bit"] or {}, rec["digits_cubic"] or {}
        lines.append(
            f"| {r} | {rec['hidden_test_rc']} | {f(ob.get('psnr'))} | {f(ob.get('ssim'), 3)} | {f(ob.get('nfe'), 0)} | "
            f"{f(cu.get('psnr'))} | {f(cu.get('ssim'), 3)} | {f(cu.get('nfe'), 0)} | {f(rec['rank_proxy_vs_ref'])} | "
            f"{rec['paired_ref']} | {f(rec['rank_proxy_vs_paired_ref'])} | "
            f"{', '.join(rec['experiments_in_scores_test']) or 'none'} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: out[k] for k in ("seed_spread_full", "seed_spread_trainonly", "cifar_diagnostic", "committed_reference_test_scores")}, indent=1, default=str))


if __name__ == "__main__":
    main()
