"""Generate the six registered v0.5 paper assets and canonical CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=240, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def architecture(path: Path) -> None:
    from gaussaudit.visualization import save_architecture_diagram

    save_architecture_diagram(path)


def main_results_table(bonsai: dict, ship: dict, split: dict, path: Path) -> None:
    plt = pyplot()
    rows = []
    for item in bonsai["actions"]:
        rows.append([
            "Bonsai", item["action"], "2048",
            f"{item['mean_psnr_effect_db']:+.4f}",
            f"{item['worst_psnr_effect_db']:+.4f}",
            f"{item['threshold_db']:.4f}", item["decision"],
        ])
    split_record = split["record"]
    split_evidence = split["evidence"]
    rows.append([
        "Bonsai", "SPARE split", "2048",
        f"{split_record['psnr_gain']:+.4f}",
        f"{split_evidence['worst_decision_effect_db']:+.4f}",
        f"{split_evidence['max_noise_drift_db']:.4f}",
        "accept" if split_record["accepted"] else "abstain",
    ])
    for record, evidence in zip(ship["records"], ship["budget_evidence"]):
        rows.append([
            "Ship", "SPARE clone", str(record["budget"]),
            f"{record['psnr_gain']:+.4f}",
            f"{evidence['worst_decision_effect_db']:+.4f}",
            f"{evidence['max_noise_drift_db']:.4f}",
            "accept" if record["accepted"] else "abstain",
        ])
    figure, axis = plt.subplots(figsize=(10.8, 3.8))
    axis.axis("off")
    table = axis.table(
        cellText=rows,
        colLabels=["Scene", "Action", "Budget", "Mean ΔPSNR", "Worst ΔPSNR", "Noise floor", "Decision"],
        cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.35)
    axis.set_title("GaussAudit v0.5 main confirmation results", pad=12)
    save(figure, path)
    plt.close(figure)


def budget_table(ship: dict, path: Path) -> None:
    plt = pyplot()
    rows = []
    for record, evidence in zip(ship["records"], ship["budget_evidence"]):
        rows.append([
            str(record["budget"]), f"{record['psnr_gain']:+.4f}",
            f"{evidence['worst_decision_effect_db']:+.4f}",
            f"{record['ssim_gain']:+.5f}", f"{record['lpips_gain']:+.5f}",
            f"{record['memory_cost']:+.1f}",
            "accept" if record["accepted"] else "abstain",
        ])
    figure, axis = plt.subplots(figsize=(9.5, 2.5))
    axis.axis("off")
    table = axis.table(
        cellText=rows,
        colLabels=["Budget", "Mean ΔPSNR", "Worst ΔPSNR", "ΔSSIM", "ΔLPIPS", "ΔMemory MiB", "Decision"],
        cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.45)
    axis.set_title("Ship frozen SPARE budget validation (4 runtime blocks)", pad=12)
    save(figure, path)
    plt.close(figure)


def runtime_stability(bonsai: dict, path: Path) -> None:
    plt = pyplot()
    actions = bonsai["actions"]
    figure, axes = plt.subplots(1, len(actions), figsize=(12, 3.4), sharey=True)
    for axis, action in zip(axes, actions):
        blocks = [row["runtime_block"] for row in action["block_summaries"]]
        means = [row["mean_psnr_effect_db"] for row in action["block_summaries"]]
        worst = [row["worst_psnr_effect_db"] for row in action["block_summaries"]]
        axis.plot(blocks, means, marker="o", color="#4c72b0", label="block mean")
        axis.scatter(blocks, worst, marker="x", color="#c44e52", s=55, label="block worst")
        axis.axhline(action["threshold_db"], color="#55a868", linestyle="--", label="max drift")
        axis.axhline(0.0, color="#777777", linewidth=0.8)
        axis.set_title(action["action"])
        axis.set_xlabel("runtime block")
        axis.set_xticks(blocks)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Paired ΔPSNR (dB)")
    axes[-1].legend(frameon=False, fontsize=8)
    figure.suptitle("Bonsai decision stability across independent runtime blocks")
    save(figure, path)
    plt.close(figure)


def decision_margin(bonsai: dict, ship: dict, split: dict, path: Path) -> None:
    """Plot the conservative margin (worst effect minus calibrated noise)."""
    plt = pyplot()
    labels, margins, colors = [], [], []
    for item in bonsai["actions"]:
        labels.append(f"Bonsai\n{item['action']} clone")
        margins.append(item["worst_psnr_effect_db"] - item["threshold_db"])
        colors.append("#55a868" if item["decision"] == "accept" else "#c44e52")
    labels.append("Bonsai\nSPARE split")
    margins.append(
        split["evidence"]["worst_decision_effect_db"]
        - split["evidence"]["certified_threshold_db"])
    colors.append("#c44e52")
    for record, evidence in zip(ship["records"], ship["budget_evidence"]):
        labels.append(f"Ship\nSPARE {record['budget']}")
        margins.append(
            evidence["worst_decision_effect_db"]
            - evidence["certified_threshold_db"])
        colors.append("#55a868" if record["accepted"] else "#c44e52")
    figure, axis = plt.subplots(figsize=(10.8, 4.2))
    axis.bar(range(len(labels)), margins, color=colors, alpha=0.85)
    axis.axhline(0.0, color="#222222", linewidth=1.1)
    axis.set_xticks(range(len(labels)), labels, fontsize=8)
    axis.set_ylabel("Worst ΔPSNR − noise floor (dB)")
    axis.set_title("Risk-certified decision margin (positive means accept)")
    axis.grid(axis="y", alpha=0.2)
    save(figure, path)
    plt.close(figure)


def write_tables(bonsai: dict, ship: dict, split: dict, output: Path) -> None:
    """Export one canonical machine-readable table used by report and paper."""
    fields = [
        "scene", "provider", "operation", "budget", "gaussian_increment",
        "mean_psnr_gain_db", "worst_psnr_gain_db", "mean_ssim_gain",
        "mean_lpips_gain", "memory_delta_mib", "time_delta_s",
        "noise_floor_db", "decision", "loo_stable",
    ]
    rows = []
    for item in bonsai["actions"]:
        rows.append({
            "scene": "bonsai", "provider": item["action"], "operation": "clone",
            "budget": 2048, "gaussian_increment": item["gaussian_increment"][0],
            "mean_psnr_gain_db": item["mean_psnr_effect_db"],
            "worst_psnr_gain_db": item["worst_psnr_effect_db"],
            "mean_ssim_gain": item["mean_ssim_effect"],
            "mean_lpips_gain": item["mean_lpips_effect"],
            "memory_delta_mib": item["mean_peak_memory_delta_mb"],
            "time_delta_s": item["mean_training_time_delta_s"],
            "noise_floor_db": item["threshold_db"], "decision": item["decision"],
            "loo_stable": item["decision_stable_under_leave_one_out"],
        })
    record, evidence = split["record"], split["evidence"]
    rows.append({
        "scene": "bonsai", "provider": "spare", "operation": "split",
        "budget": record["budget"], "gaussian_increment": record["gaussian_increment"],
        "mean_psnr_gain_db": record["psnr_gain"],
        "worst_psnr_gain_db": evidence["worst_decision_effect_db"],
        "mean_ssim_gain": record["ssim_gain"], "mean_lpips_gain": record["lpips_gain"],
        "memory_delta_mib": record["memory_cost"], "time_delta_s": record["training_time"],
        "noise_floor_db": evidence["certified_threshold_db"],
        "decision": evidence["decision"],
        "loo_stable": evidence["decision_stable_under_leave_one_out"],
    })
    for record, evidence in zip(ship["records"], ship["budget_evidence"]):
        rows.append({
            "scene": "ship", "provider": "spare", "operation": "clone",
            "budget": record["budget"], "gaussian_increment": record["gaussian_increment"],
            "mean_psnr_gain_db": record["psnr_gain"],
            "worst_psnr_gain_db": evidence["worst_decision_effect_db"],
            "mean_ssim_gain": record["ssim_gain"], "mean_lpips_gain": record["lpips_gain"],
            "memory_delta_mib": record["memory_cost"], "time_delta_s": record["training_time"],
            "noise_floor_db": evidence["certified_threshold_db"],
            "decision": evidence["decision"],
            "loo_stable": evidence["decision_stable_under_leave_one_out"],
        })
    with open(output / "final_results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def decision_flow(path: Path) -> None:
    plt = pyplot()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    figure, axis = plt.subplots(figsize=(10.5, 4.1))
    axis.set_xlim(0, 10.5)
    axis.set_ylim(0, 4.1)
    axis.axis("off")
    boxes = [
        (0.4, 2.55, 1.6, 0.8, "Frozen\nproposal"),
        (2.4, 2.55, 1.8, 0.8, "Fresh runtime\nblocks"),
        (4.6, 2.55, 1.8, 0.8, "Max no-op drift\n+ paired effects"),
        (6.8, 2.55, 1.8, 0.8, "All effects\nabove floor?"),
        (8.9, 2.9, 1.3, 0.7, "Certificate\n+ apply"),
        (8.9, 1.25, 1.3, 0.7, "Abstain\n(no write)"),
    ]
    for index, (x, y, w, h, label) in enumerate(boxes):
        color = "#55a868" if index == 4 else "#c44e52" if index == 5 else "#4c72b0"
        axis.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05",
            edgecolor=color, facecolor=color, alpha=0.16, linewidth=1.4,
        ))
        axis.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)
    for start, end in [((2.0, 2.95), (2.4, 2.95)), ((4.2, 2.95), (4.6, 2.95)), ((6.4, 2.95), (6.8, 2.95))]:
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13))
    axis.add_patch(FancyArrowPatch((8.6, 3.05), (8.9, 3.25), arrowstyle="-|>", mutation_scale=13))
    axis.text(8.30, 3.52, "yes + resource feasible", ha="center", fontsize=8)
    axis.add_patch(FancyArrowPatch((7.7, 2.55), (9.1, 1.95), arrowstyle="-|>", mutation_scale=13))
    axis.text(8.15, 2.05, "no / unstable", ha="center", fontsize=8)
    axis.set_title("Certificate-based topology decision flow")
    save(figure, path)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bonsai",
        default="results/v0_5/bonsai_confirmation/decision_evidence.json")
    parser.add_argument(
        "--ship",
        default="results/v0_5/scene_validation/decision_evidence.json")
    parser.add_argument(
        "--split",
        default="results/v0_5/split_validation/decision_evidence.json")
    parser.add_argument("--output", default="results/v0_5/figures")
    args = parser.parse_args()
    output = Path(args.output)
    bonsai, ship, split = load(args.bonsai), load(args.ship), load(args.split)
    architecture(output / "architecture.png")
    write_tables(bonsai, ship, split, output.parent)
    main_results_table(bonsai, ship, split, output / "main_results_table.png")
    budget_table(ship, output / "budget_table.png")
    runtime_stability(bonsai, output / "runtime_stability.png")
    decision_margin(bonsai, ship, split, output / "decision_margin.png")
    decision_flow(output / "decision_flow.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
