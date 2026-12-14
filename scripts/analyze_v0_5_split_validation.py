"""Summarize one matched-budget Bonsai split validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from gaussaudit.budget import summarize_budget_replicates


BLOCKS = (1, 2, 3, 4)
SEEDS = (3407, 6000, 9001)


def load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", required=True)
    parser.add_argument("--no-op-root", required=True)
    parser.add_argument("--output-root", default="results/v0_5/split_validation")
    args = parser.parse_args()
    split_root = Path(args.split_root).resolve()
    no_op_root = Path(args.no_op_root).resolve()
    output_root = Path(args.output_root)

    replicates = []
    raw_results = []
    for block in BLOCKS:
        no_ops, directs = [], []
        for seed in SEEDS:
            no_op_path = (
                no_op_root / f"block_{block}" / "no_op" / "bonsai" / "no_op"
                / f"seed_{seed}" / "result.json"
            )
            direct_path = split_root / f"block_{block}" / f"seed_{seed}" / "result.json"
            no_op, direct = load(no_op_path), load(direct_path)
            if len(no_op.get("heldout_views", [])) != 37:
                raise ValueError("split no-op does not use all 37 Bonsai test cameras")
            if no_op.get("heldout_views") != direct.get("heldout_views"):
                raise ValueError("split and no-op held-out views differ")
            increment = int(direct["gaussian_count_after_training"]) - int(
                no_op["gaussian_count_after_training"]
            )
            if increment != 2048:
                raise ValueError("split Gaussian increment is not matched to 2048")
            no_ops.append(no_op)
            directs.append(direct)
            target = output_root / "raw" / f"block_{block}" / f"seed_{seed}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(direct_path, target)
            raw_results.append({
                "runtime_block": block,
                "seed": seed,
                "path": target.as_posix(),
                "sha256": sha256(target),
            })
        replicates.append({
            "replicate_id": f"block_{block}",
            "no_op": no_ops,
            "direct": directs,
        })

    record, evidence = summarize_budget_replicates(
        scene="bonsai",
        budget=2048,
        decision_replicates=replicates,
        quality_replicates=replicates,
        minimum_gain_db=0.0,
    )
    full_decision = "accept" if record["accepted"] else "abstain"
    evidence["block_summaries"] = [
        {
            "runtime_block": int(row["replicate_id"].split("_")[-1]),
            "mean_psnr_effect_db": row["mean_psnr_effect_db"],
            "worst_psnr_effect_db": row["worst_psnr_effect_db"],
            "all_seed_effects_above_threshold": all(
                value > evidence["certified_threshold_db"]
                for value in row["psnr_effects_db"]
            ),
        }
        for row in evidence["decision_replicates"]
    ]
    evidence["leave_one_runtime_out"] = []
    for held_out in BLOCKS:
        kept = [
            replicate for replicate in replicates
            if replicate["replicate_id"] != f"block_{held_out}"
        ]
        loo_record, loo_evidence = summarize_budget_replicates(
            scene="bonsai",
            budget=2048,
            decision_replicates=kept,
            quality_replicates=kept,
            minimum_gain_db=0.0,
        )
        evidence["leave_one_runtime_out"].append({
            "held_out_runtime_block": held_out,
            "threshold_db": loo_evidence["certified_threshold_db"],
            "worst_effect_db": loo_evidence["worst_decision_effect_db"],
            "decision": "accept" if loo_record["accepted"] else "abstain",
        })
    evidence["decision_stable_under_leave_one_out"] = all(
        row["decision"] == full_decision
        for row in evidence["leave_one_runtime_out"]
    )
    payload = {
        "schema_version": "gaussaudit.v0_5_split_validation_result.v1",
        "operation": "split",
        "record": record,
        "evidence": evidence,
        "raw_results": raw_results,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "decision_evidence.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = [
        "# Bonsai Matched-Budget Split Validation",
        "",
        "- operation：split",
        "- parent budget / net Gaussian increment：2048 / 2048",
        "- runtime blocks：4",
        "- seeds per block：3",
        "- held-out views：37",
        f"- mean PSNR effect：`{record['psnr_gain']:+.8f} dB`",
        f"- worst PSNR effect：`{evidence['worst_decision_effect_db']:+.8f} dB`",
        f"- max no-op drift：`{evidence['max_noise_drift_db']:.8f} dB`",
        f"- mean SSIM effect：`{record['ssim_gain']:+.8f}`",
        f"- mean LPIPS effect：`{record['lpips_gain']:+.8f}`",
        f"- decision：**{'accept' if record['accepted'] else 'abstain'}**",
        "",
        "该实验只验证相同审计流程适用于 split，不用于声称 split 优于 clone。",
    ]
    decision_text = "\n".join(report) + "\n"
    (output_root / "decision_report.md").write_text(decision_text, encoding="utf-8")
    (output_root / "split_decision_report.md").write_text(
        decision_text, encoding="utf-8"
    )

    fields = [
        "scene", "operation", "budget", "gaussian_increment", "psnr_gain",
        "worst_psnr_gain", "ssim_gain", "lpips_gain", "memory_cost",
        "training_time", "noise_floor", "decision", "leave_one_out_stable",
    ]
    with (output_root / "split_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "scene": "bonsai",
            "operation": "split",
            "budget": 2048,
            "gaussian_increment": record["gaussian_increment"],
            "psnr_gain": record["psnr_gain"],
            "worst_psnr_gain": evidence["worst_decision_effect_db"],
            "ssim_gain": record["ssim_gain"],
            "lpips_gain": record["lpips_gain"],
            "memory_cost": record["memory_cost"],
            "training_time": record["training_time"],
            "noise_floor": evidence["certified_threshold_db"],
            "decision": full_decision,
            "leave_one_out_stable": evidence["decision_stable_under_leave_one_out"],
        })

    stability = [
        "# Bonsai Split Leave-One-Runtime-Out Stability",
        "",
        f"- full decision：**{full_decision}**",
        f"- decision stable：**{evidence['decision_stable_under_leave_one_out']}**",
        "",
        "| Block | Mean ΔPSNR | Worst ΔPSNR | Full threshold |",
        "|---:|---:|---:|---:|",
    ]
    for row in evidence["block_summaries"]:
        stability.append(
            f"| {row['runtime_block']} | {row['mean_psnr_effect_db']:+.8f} | "
            f"{row['worst_psnr_effect_db']:+.8f} | "
            f"{evidence['certified_threshold_db']:.8f} |"
        )
    stability.extend([
        "",
        "| Held-out block | Recomputed threshold | Kept worst effect | Decision |",
        "|---:|---:|---:|---|",
    ])
    for row in evidence["leave_one_runtime_out"]:
        stability.append(
            f"| {row['held_out_runtime_block']} | {row['threshold_db']:.8f} | "
            f"{row['worst_effect_db']:+.8f} | {row['decision']} |"
        )
    (output_root / "split_runtime_stability.md").write_text(
        "\n".join(stability) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
