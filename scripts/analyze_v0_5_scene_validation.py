"""Summarize the frozen v0.5 Ship SPARE budget validation."""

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
BUDGETS = (512, 1024, 2048)


def load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_runtime_stability(
    *, record: dict, details: dict, replicates: list[dict]
) -> None:
    """Attach block summaries and frozen leave-one-runtime-out decisions."""
    full_decision = "accept" if record["accepted"] else "abstain"
    details["block_summaries"] = [
        {
            "runtime_block": int(row["replicate_id"].split("_")[-1]),
            "mean_psnr_effect_db": row["mean_psnr_effect_db"],
            "worst_psnr_effect_db": row["worst_psnr_effect_db"],
            "all_seed_effects_above_threshold": all(
                value > details["certified_threshold_db"]
                for value in row["psnr_effects_db"]
            ),
        }
        for row in details["decision_replicates"]
    ]
    leave_one_out = []
    for held_out in BLOCKS:
        kept = [
            replicate for replicate in replicates
            if replicate["replicate_id"] != f"block_{held_out}"
        ]
        loo_record, loo_details = summarize_budget_replicates(
            scene="ship",
            budget=record["budget"],
            decision_replicates=kept,
            quality_replicates=kept,
            minimum_gain_db=0.0,
        )
        leave_one_out.append({
            "held_out_runtime_block": held_out,
            "threshold_db": loo_details["certified_threshold_db"],
            "worst_effect_db": loo_details["worst_decision_effect_db"],
            "decision": "accept" if loo_record["accepted"] else "abstain",
        })
    details["leave_one_runtime_out"] = leave_one_out
    details["decision_stable_under_leave_one_out"] = all(
        row["decision"] == full_decision for row in leave_one_out
    )


def locate(root: Path, block: int, action: str, seed: int) -> Path:
    branch = "no_op" if action == "no_op" else "direct"
    return (
        root / f"block_{block}" / action / "ship" / branch
        / f"seed_{seed}" / "result.json"
    )


def validate(payload: dict, *, branch: str, seed: int) -> tuple[str, ...]:
    if payload.get("schema_version") != "graph_cda_replay.v1":
        raise ValueError("unsupported result schema")
    if payload.get("scene") != "ship" or payload.get("experiment_branch") != branch:
        raise ValueError("scene or branch identity mismatch")
    if int(payload.get("rollout_seed")) != seed:
        raise ValueError("seed identity mismatch")
    if int(payload.get("replay_steps")) != 3000:
        raise ValueError("replay length differs from frozen protocol")
    views = tuple(payload.get("heldout_views", []))
    if len(views) != 25:
        raise ValueError("Ship validation must use all 25 test cameras")
    if "extended_quality" not in payload:
        raise ValueError("extended metrics are missing")
    return views


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", default="results/v0_5/scene_validation")
    args = parser.parse_args()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root)

    expected_views = None
    no_ops = {}
    directs = {}
    raw_index = []
    for block in BLOCKS:
        no_ops[block] = []
        for seed in SEEDS:
            source = locate(input_root, block, "no_op", seed)
            payload = load(source)
            views = validate(payload, branch="no_op", seed=seed)
            expected_views = views if expected_views is None else expected_views
            if views != expected_views:
                raise ValueError("held-out camera identity differs")
            no_ops[block].append(payload)
            target = output_root / "raw" / f"block_{block}" / "no_op" / f"seed_{seed}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            raw_index.append({"path": target.as_posix(), "sha256": sha256(target)})

        for budget in BUDGETS:
            action = f"spare_{budget}"
            directs[(block, budget)] = []
            for seed in SEEDS:
                source = locate(input_root, block, action, seed)
                payload = load(source)
                views = validate(payload, branch="direct", seed=seed)
                if views != expected_views:
                    raise ValueError("held-out camera identity differs")
                directs[(block, budget)].append(payload)
                target = output_root / "raw" / f"block_{block}" / action / f"seed_{seed}.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                raw_index.append({"path": target.as_posix(), "sha256": sha256(target)})

    records = []
    evidence = []
    for budget in BUDGETS:
        replicates = [
            {
                "replicate_id": f"block_{block}",
                "no_op": no_ops[block],
                "direct": directs[(block, budget)],
            }
            for block in BLOCKS
        ]
        record, details = summarize_budget_replicates(
            scene="ship",
            budget=budget,
            decision_replicates=replicates,
            quality_replicates=replicates,
            minimum_gain_db=0.0,
        )
        add_runtime_stability(
            record=record, details=details, replicates=replicates
        )
        records.append(record)
        evidence.append(details)

    dump(output_root / "decision_evidence.json", {
        "schema_version": "gaussaudit.v0_5_scene_validation.v1",
        "scene": "ship",
        "scene_status": "existing frozen development scene; not untouched",
        "runtime_blocks": list(BLOCKS),
        "outer_seeds": list(SEEDS),
        "heldout_views": list(expected_views or ()),
        "records": records,
        "budget_evidence": evidence,
        "raw_results": raw_index,
    })

    fields = [
        "scene", "budget", "gaussian_increment", "psnr_gain", "ssim_gain",
        "lpips_gain", "memory_cost", "training_time", "accepted",
        "runtime_replicates",
    ]
    for summary_name in ("summary.csv", "ship_budget_summary.csv"):
        handle = (output_root / summary_name).open(
            "w", newline="", encoding="utf-8"
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in fields})
        handle.close()

    with (output_root / "ship_runtime_blocks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        block_fields = [
            "budget", "runtime_block", "mean_psnr_effect_db",
            "worst_psnr_effect_db", "certified_threshold_db",
            "all_seed_effects_above_threshold",
        ]
        writer = csv.DictWriter(handle, fieldnames=block_fields)
        writer.writeheader()
        for record, details in zip(records, evidence):
            for block in details["block_summaries"]:
                writer.writerow({
                    "budget": record["budget"],
                    **block,
                    "certified_threshold_db": details["certified_threshold_db"],
                })

    lines = [
        "# Ship v0.5 Frozen Scene Validation",
        "",
        "Ship 是已有冻结开发场景，不是 untouched validation。该实验只回答第二场景复验。",
        "",
        f"- runtime blocks：{len(BLOCKS)}",
        f"- seeds per block：{len(SEEDS)}",
        f"- held-out views：{len(expected_views or ())}",
        "",
        "| Budget | Mean PSNR | Worst PSNR | Noise floor | Mean SSIM | Mean LPIPS | ΔMemory | Decision |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record, details in zip(records, evidence):
        lines.append(
            f"| {record['budget']} | {record['psnr_gain']:+.8f} | "
            f"{details['worst_decision_effect_db']:+.8f} | "
            f"{details['max_noise_drift_db']:.8f} | "
            f"{record['ssim_gain']:+.8f} | {record['lpips_gain']:+.8f} | "
            f"{record['memory_cost']:+.1f} MiB | "
            f"{'accept' if record['accepted'] else 'abstain'} |"
        )
    lines.extend([
        "",
        "所有 decision 使用冻结的 max same-seed no-op drift；secondary metrics 不改变主 gate。",
    ])
    decision_text = "\n".join(lines) + "\n"
    (output_root / "decision_report.md").write_text(decision_text, encoding="utf-8")
    (output_root / "ship_decision_report.md").write_text(
        decision_text, encoding="utf-8"
    )

    stability = [
        "# Ship Leave-One-Runtime-Out Stability",
        "",
        "runtime block 是独立实验单元。每次删除一个 block 后，使用剩余 no-op blocks 重新计算 max same-seed drift，未修改规则。",
        "",
    ]
    for record, details in zip(records, evidence):
        stability.extend([
            f"## Budget {record['budget']}",
            "",
            f"- full decision：**{'accept' if record['accepted'] else 'abstain'}**",
            f"- decision stable：**{details['decision_stable_under_leave_one_out']}**",
            "",
            "| Block | Mean ΔPSNR | Worst ΔPSNR | Full threshold |",
            "|---:|---:|---:|---:|",
        ])
        for block in details["block_summaries"]:
            stability.append(
                f"| {block['runtime_block']} | {block['mean_psnr_effect_db']:+.8f} | "
                f"{block['worst_psnr_effect_db']:+.8f} | "
                f"{details['certified_threshold_db']:.8f} |"
            )
        stability.extend([
            "",
            "| Held-out block | Recomputed threshold | Kept worst effect | Decision |",
            "|---:|---:|---:|---|",
        ])
        for row in details["leave_one_runtime_out"]:
            stability.append(
                f"| {row['held_out_runtime_block']} | {row['threshold_db']:.8f} | "
                f"{row['worst_effect_db']:+.8f} | {row['decision']} |"
            )
        stability.append("")
    (output_root / "ship_runtime_stability.md").write_text(
        "\n".join(stability).rstrip() + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
