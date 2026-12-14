"""Headless, paper-oriented figures for GaussAudit evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_architecture_diagram(path: str | Path) -> None:
    plt = _pyplot()
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    labels = [
        "Proposal\n(provider-preserving)",
        "Counterfactual rollout\n(no-op vs. direct)",
        "Runtime calibration\n(seed × runtime block)",
        "Risk certificate\n(action + checkpoint hash)",
        "Immutable apply\n(new checkpoint)",
    ]
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974"]
    figure, axis = plt.subplots(figsize=(12, 2.65), constrained_layout=True)
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 2.6)
    axis.axis("off")
    centers = [1.2, 3.6, 6.0, 8.4, 10.8]
    for index, (center, label, color) in enumerate(zip(centers, labels, colors)):
        box = FancyBboxPatch(
            (center - 0.95, 0.75), 1.9, 1.1,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            linewidth=1.4, edgecolor=color, facecolor=color, alpha=0.16)
        axis.add_patch(box)
        axis.text(center, 1.30, label, ha="center", va="center", fontsize=9.5)
        if index < len(centers) - 1:
            axis.add_patch(FancyArrowPatch(
                (center + 0.98, 1.30), (centers[index + 1] - 0.98, 1.30),
                arrowstyle="-|>", mutation_scale=14, linewidth=1.2,
                color="#444444"))
    axis.text(
        6.0, 0.32,
        "Resource-aware controller selects only among risk-qualified budgets; "
        "abstention never authorizes apply.",
        ha="center", va="center", fontsize=9, color="#333333")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=240, transparent=False)
    figure.savefig(target.with_suffix(".pdf"))
    plt.close(figure)


def save_runtime_drift_distribution(report: dict[str, Any], path: str | Path) -> None:
    plt = _pyplot()
    calibration = report["calibration"]
    values = calibration["noise_drifts_db"]
    figure, axis = plt.subplots(figsize=(6.4, 3.5), constrained_layout=True)
    axis.scatter(
        values, [1.0] * len(values), color="#4c72b0", s=72,
        edgecolor="white", linewidth=0.8, zorder=3,
        label=f"Observed same-seed drifts (n={len(values)})")
    axis.axvline(
        calibration["old_max_threshold_db"], color="#55a868",
        linestyle="--", linewidth=2,
        label=f"max drift = {calibration['old_max_threshold_db']:.4f} dB")
    axis.axvline(
        calibration["uncertainty_threshold_db"], color="#c44e52",
        linestyle="-.", linewidth=2,
        label=("mean + 2 std = "
               f"{calibration['uncertainty_threshold_db']:.4f} dB"))
    axis.set_xlabel("Absolute same-seed no-op PSNR drift (dB)")
    axis.set_yticks([])
    axis.set_ylim(0.82, 1.18)
    axis.set_title("Runtime drift calibration (individual observations)")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.22)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=240)
    figure.savefig(target.with_suffix(".pdf"))
    plt.close(figure)


def save_action_spatial_projection(
    checkpoint_path: str | Path, rejected_proposal: dict[str, Any],
    accepted_proposal: dict[str, Any], path: str | Path, *,
    background_sample: int = 20000, seed: int = 3407,
) -> None:
    """Plot action membership without calling individual Gaussians good/bad."""
    import numpy as np
    import torch

    plt = _pyplot()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    xyz = payload[0][1].detach().cpu().numpy()
    rejected = np.asarray(rejected_proposal["candidate_indices"], dtype=np.int64)
    accepted_all = np.asarray(accepted_proposal["candidate_indices"], dtype=np.int64)
    if not set(rejected.tolist()).issubset(set(accepted_all.tolist())):
        raise ValueError("rejected proposal must be a prefix subset of accepted action")
    additional = np.asarray(
        sorted(set(accepted_all.tolist()) - set(rejected.tolist())), dtype=np.int64)
    generator = np.random.default_rng(seed)
    count = min(int(background_sample), len(xyz))
    background = generator.choice(len(xyz), size=count, replace=False)
    selected = np.unique(np.concatenate([background, rejected, additional]))
    centered = xyz[selected] - xyz[selected].mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projection = (xyz - xyz[selected].mean(axis=0, keepdims=True)) @ vh[:2].T

    figure, axis = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)
    axis.scatter(
        projection[background, 0], projection[background, 1], s=1,
        color="#bdbdbd", alpha=0.16, rasterized=True, label="Scene Gaussians")
    axis.scatter(
        projection[additional, 0], projection[additional, 1], s=7,
        color="#55a868", alpha=0.70,
        label="Additional parents in accepted Top-2048")
    axis.scatter(
        projection[rejected, 0], projection[rejected, 1], s=16,
        marker="x", linewidths=0.8, color="#c44e52",
        label="Top-128 prefix (action abstained)")
    axis.set_xlabel("PCA axis 1")
    axis.set_ylabel("PCA axis 2")
    axis.set_title("Spatial support of rejected and accepted budget actions")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(alpha=0.15)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=240)
    figure.savefig(target.with_suffix(".pdf"))
    plt.close(figure)
