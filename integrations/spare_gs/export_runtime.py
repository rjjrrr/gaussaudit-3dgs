"""Drop-in exporter for the official SPARE-GS training process.

Usage inside ``train_3dgs_ours.py`` immediately before a densification event::

    from export_runtime import export_spare_runtime_csv
    export_spare_runtime_csv(
        gaussians, online_budget_manager, iteration,
        "artifacts/spare_runtime_i3000.csv")

This calls SPARE-GS's real ``get_densify_weight``. GaussAudit imports the
result; it does not recreate or rename SPARE-GS's regional-budget method.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch


@torch.no_grad()
def export_spare_runtime_csv(gaussians, budget_manager, iteration: int, path: str):
    gradient = gaussians.xyz_gradient_accum / torch.clamp(
        gaussians.denom, min=1e-6)
    gradient[torch.isnan(gradient)] = 0.0
    gradient[torch.isinf(gradient)] = 0.0
    gradient_norm = torch.linalg.vector_norm(gradient, dim=-1).reshape(-1)
    densify_weight = budget_manager.get_densify_weight(
        gaussians, int(iteration), grad_vars=gradient).reshape(-1)
    if gradient_norm.numel() != densify_weight.numel():
        raise ValueError("SPARE-GS weight and gradient lengths differ")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gaussian_index", "gradient_norm", "densify_weight"])
        for index, (grad, weight) in enumerate(zip(
                gradient_norm.cpu().tolist(), densify_weight.cpu().tolist())):
            writer.writerow([index, float(grad), float(weight)])
    return {
        "iteration": int(iteration),
        "gaussian_count": int(gradient_norm.numel()),
        "path": str(target.resolve()),
    }

