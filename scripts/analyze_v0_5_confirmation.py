"""Validate and summarize the frozen v0.5 Bonsai confirmation.

Runtime blocks are the independent units.  The script preserves the existing
max same-seed no-op drift rule and refuses incomplete or mixed-view evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
from itertools import combinations
from pathlib import Path


ACTIONS = ("spare", "gradient", "random")
BLOCKS = (1, 2, 3, 4)
SEEDS = (3407, 6000, 9001)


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
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def result_path(root: Path, block: int, action: str, seed: int) -> Path:
    branch = "no_op" if action == "no_op" else "direct"
    return (
        root / f"block_{block}" / action / "bonsai" / branch
        / f"seed_{seed}" / "result.json"
    )


def validate_result(payload: dict, *, action: str, seed: int) -> tuple[str, ...]:
    branch = "no_op" if action == "no_op" else "direct"
    if payload.get("schema_version") != "graph_cda_replay.v1":
        raise ValueError("unsupported replay result")
    if payload.get("scene") != "bonsai":
        raise ValueError("confirmation contains a non-Bonsai result")
    if payload.get("experiment_branch") != branch:
        raise ValueError(f"wrong branch for {action}")
    if int(payload.get("rollout_seed")) != seed:
        raise ValueError("seed identity mismatch")
    if int(payload.get("replay_steps")) != 3000:
        raise ValueError("replay length differs from frozen protocol")
    views = tuple(payload.get("heldout_views", []))
    if not views:
        raise ValueError("all-view confirmation has no held-out cameras")
    if "extended_quality" not in payload:
        raise ValueError("confirmation result lacks extended quality")
    return views


def action_effect(direct: dict, no_op: dict) -> dict[str, float]:
    return {
        "psnr": float(direct["metrics_after"]["psnr"])
        - float(no_op["metrics_after"]["psnr"]),
        "ssim": float(direct["metrics_after"]["ssim"])
        - float(no_op["metrics_after"]["ssim"]),
        "l1": float(direct["metrics_after"]["l1"])
        - float(no_op["metrics_after"]["l1"]),
        "lpips": float(direct["extended_quality"]["mean"]["lpips"])
        - float(no_op["extended_quality"]["mean"]["lpips"]),
        "seconds": float(direct["resource"]["seconds"])
        - float(no_op["resource"]["seconds"]),
        "peak_memory_mb": float(direct["resource"]["peak_memory_mb"])
        - float(no_op["resource"]["peak_memory_mb"]),
        "gaussian_increment": int(direct["gaussian_count_after_training"])
        - int(no_op["gaussian_count_after_training"]),
    }


def threshold_for_blocks(results: dict, blocks: tuple[int, ...]) -> tuple[float, list[float]]:
    drifts = []
    for left, right in combinations(blocks, 2):
        for seed in SEEDS:
            left_psnr = float(results[(left, "no_op", seed)]["metrics_after"]["psnr"])
            right_psnr = float(results[(right, "no_op", seed)]["metrics_after"]["psnr"])
            drifts.append(abs(left_psnr - right_psnr))
    return max(drifts), drifts


def summarize_action(results: dict, action: str, threshold: float) -> dict:
    rows = []
    block_rows = []
    for block in BLOCKS:
        effects = []
        for seed in SEEDS:
            effect = action_effect(
                results[(block, action, seed)],
                results[(block, "no_op", seed)],
            )
            effect.update({"runtime_block": block, "seed": seed})
            rows.append(effect)
            effects.append(effect["psnr"])
        block_rows.append({
            "runtime_block": block,
            "mean_psnr_effect_db": statistics.fmean(effects),
            "worst_psnr_effect_db": min(effects),
            "all_seed_effects_above_threshold": all(value > threshold for value in effects),
        })

    psnr = [row["psnr"] for row in rows]
    leave_one_out = []
    for held_out in BLOCKS:
        kept = tuple(block for block in BLOCKS if block != held_out)
        loo_threshold, _ = threshold_for_blocks(results, kept)
        kept_effects = [
            row["psnr"] for row in rows if row["runtime_block"] in kept
        ]
        leave_one_out.append({
            "held_out_runtime_block": held_out,
            "threshold_db": loo_threshold,
            "worst_effect_db": min(kept_effects),
            "decision": "accept" if all(value > loo_threshold for value in kept_effects) else "abstain",
        })

    full_decision = "accept" if all(value > threshold for value in psnr) else "abstain"
    return {
        "action": action,
        "runtime_block_count": len(BLOCKS),
        "seed_count_per_block": len(SEEDS),
        "effect_count": len(rows),
        "threshold_db": threshold,
        "mean_psnr_effect_db": statistics.fmean(psnr),
        "worst_psnr_effect_db": min(psnr),
        "mean_ssim_effect": statistics.fmean(row["ssim"] for row in rows),
        "mean_lpips_effect": statistics.fmean(row["lpips"] for row in rows),
        "gaussian_increment": sorted({row["gaussian_increment"] for row in rows}),
        "mean_training_time_delta_s": statistics.fmean(row["seconds"] for row in rows),
        "median_training_time_delta_s": statistics.median(row["seconds"] for row in rows),
        "mean_peak_memory_delta_mb": statistics.fmean(row["peak_memory_mb"] for row in rows),
        "decision": full_decision,
        "block_summaries": block_rows,
        "leave_one_runtime_out": leave_one_out,
        "decision_stable_under_leave_one_out": all(
            row["decision"] == full_decision for row in leave_one_out
        ),
        "effects": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument(
        "--output-root",
        default="results/v0_5/bonsai_confirmation",
    )
    args = parser.parse_args()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root)

    results = {}
    expected_views = None
    raw_hashes = []
    for block in BLOCKS:
        for action in ("no_op",) + ACTIONS:
            for seed in SEEDS:
                source = result_path(input_root, block, action, seed)
                if not source.is_file():
                    raise FileNotFoundError(source)
                payload = load(source)
                views = validate_result(payload, action=action, seed=seed)
                if expected_views is None:
                    expected_views = views
                elif views != expected_views:
                    raise ValueError("held-out camera identity differs across results")
                results[(block, action, seed)] = payload
                target = output_root / "raw" / f"block_{block}" / action / f"seed_{seed}.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                raw_hashes.append({
                    "runtime_block": block,
                    "action": action,
                    "seed": seed,
                    "path": target.as_posix(),
                    "sha256": sha256(target),
                })

    threshold, drifts = threshold_for_blocks(results, BLOCKS)
    action_summaries = [
        summarize_action(results, action, threshold) for action in ACTIONS
    ]
    evidence = {
        "schema_version": "gaussaudit.v0_5_bonsai_confirmation.v1",
        "scene": "bonsai",
        "runtime_blocks": list(BLOCKS),
        "outer_seeds": list(SEEDS),
        "heldout_view_count": len(expected_views or ()),
        "heldout_views": list(expected_views or ()),
        "replay_steps": 3000,
        "threshold_rule": "max same-seed no-op drift across runtime blocks",
        "max_no_op_drift_db": threshold,
        "no_op_drifts_db": drifts,
        "actions": action_summaries,
        "raw_results": raw_hashes,
    }
    dump(output_root / "decision_evidence.json", evidence)

    with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "action", "runtime_blocks", "seeds_per_block", "heldout_views",
            "gaussian_increment", "mean_psnr_effect_db", "worst_psnr_effect_db",
            "mean_ssim_effect", "mean_lpips_effect", "max_no_op_drift_db",
            "median_training_time_delta_s", "mean_peak_memory_delta_mb",
            "decision", "leave_one_out_stable",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in action_summaries:
            writer.writerow({
                "action": row["action"],
                "runtime_blocks": row["runtime_block_count"],
                "seeds_per_block": row["seed_count_per_block"],
                "heldout_views": len(expected_views or ()),
                "gaussian_increment": row["gaussian_increment"][0],
                "mean_psnr_effect_db": row["mean_psnr_effect_db"],
                "worst_psnr_effect_db": row["worst_psnr_effect_db"],
                "mean_ssim_effect": row["mean_ssim_effect"],
                "mean_lpips_effect": row["mean_lpips_effect"],
                "max_no_op_drift_db": threshold,
                "median_training_time_delta_s": row["median_training_time_delta_s"],
                "mean_peak_memory_delta_mb": row["mean_peak_memory_delta_mb"],
                "decision": row["decision"],
                "leave_one_out_stable": row["decision_stable_under_leave_one_out"],
            })

    decision_lines = [
        "# Bonsai v0.5 决策报告",
        "",
        f"- runtime blocks：{len(BLOCKS)}",
        f"- seeds per block：{len(SEEDS)}",
        f"- held-out views：{len(expected_views or ())}",
        f"- max same-seed no-op drift：`{threshold:.8f} dB`",
        "",
        "| Action | Mean PSNR | Worst PSNR | Mean SSIM | Mean LPIPS | Decision | LOO stable |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in action_summaries:
        decision_lines.append(
            f"| {row['action']} | {row['mean_psnr_effect_db']:+.8f} | "
            f"{row['worst_psnr_effect_db']:+.8f} | {row['mean_ssim_effect']:+.8f} | "
            f"{row['mean_lpips_effect']:+.8f} | {row['decision']} | "
            f"{row['decision_stable_under_leave_one_out']} |"
        )
    decision_lines.extend([
        "",
        "接受条件沿用冻结规则：全部 12 个 paired PSNR effects 必须严格高于 max no-op drift。",
        "LPIPS、SSIM 与资源指标不改变主 decision。",
    ])
    (output_root / "decision_report.md").write_text(
        "\n".join(decision_lines) + "\n", encoding="utf-8"
    )

    runtime_lines = [
        "# Bonsai v0.5 Runtime 报告",
        "",
        "资源差值均为同 runtime block、同 seed 的 direct minus no-op。",
        "",
        "| Action | Training Δ median | Training Δ IQR | Peak memory Δ mean |",
        "|---|---:|---:|---:|",
    ]
    for row in action_summaries:
        times = [item["seconds"] for item in row["effects"]]
        runtime_lines.append(
            f"| {row['action']} | {statistics.median(times):+.3f} s | "
            f"[{percentile(times, 0.25):+.3f}, {percentile(times, 0.75):+.3f}] s | "
            f"{row['mean_peak_memory_delta_mb']:+.1f} MiB |"
        )
    runtime_lines.extend([
        "",
        "短时训练时间受 GPU clock 与温度影响，论文只报告 median/IQR，"
        "不把细小非单调差异解释为预算效率排序。",
    ])
    (output_root / "runtime_report.md").write_text(
        "\n".join(runtime_lines) + "\n", encoding="utf-8"
    )

    analysis_lines = [
        "# Runtime Block Stability Analysis",
        "",
        "统计单位是 runtime block；三个 outer seeds 是 block 内重复，不作为独立 runtime 样本。",
        "",
        f"完整四 block 的 max same-seed no-op drift 为 `{threshold:.8f} dB`。",
        "",
    ]
    for row in action_summaries:
        analysis_lines.extend([
            f"## {row['action']}",
            "",
            "| Block | Mean effect | Worst effect | All seeds above full threshold |",
            "|---:|---:|---:|---|",
        ])
        for block_row in row["block_summaries"]:
            analysis_lines.append(
                f"| {block_row['runtime_block']} | "
                f"{block_row['mean_psnr_effect_db']:+.8f} | "
                f"{block_row['worst_psnr_effect_db']:+.8f} | "
                f"{block_row['all_seed_effects_above_threshold']} |"
            )
        analysis_lines.extend([
            "",
            "| Held-out block | LOO threshold | LOO worst effect | Decision |",
            "|---:|---:|---:|---|",
        ])
        for loo in row["leave_one_runtime_out"]:
            analysis_lines.append(
                f"| {loo['held_out_runtime_block']} | {loo['threshold_db']:.8f} | "
                f"{loo['worst_effect_db']:+.8f} | {loo['decision']} |"
            )
        analysis_lines.extend([
            "",
            f"Full decision：**{row['decision']}**；"
            f"leave-one-runtime-out stable：**{row['decision_stable_under_leave_one_out']}**。",
            "",
        ])
    Path("runtime_block_analysis.md").write_text(
        "\n".join(analysis_lines) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
