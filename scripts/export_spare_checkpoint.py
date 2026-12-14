"""Export official SPARE-GS weights from an accumulated Graphdeco checkpoint."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace


def checkpoint_runtime_state(path: str):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    capture, iteration = payload[0], int(payload[1])
    xyz = capture[1].detach()
    max_radii = capture[7].detach()
    gradient_accum = capture[8].detach()
    denom = capture[9].detach()
    if not (len(xyz) == len(max_radii) == len(gradient_accum) == len(denom)):
        raise ValueError("checkpoint runtime-stat lengths differ")
    if float(denom.sum()) <= 0 or float(gradient_accum.abs().sum()) <= 0:
        raise ValueError(
            "checkpoint has reset/empty densification statistics; export "
            "immediately before a densification event")
    return SimpleNamespace(
        get_xyz=xyz,
        max_radii2D=max_radii,
        xyz_gradient_accum=gradient_accum,
        denom=denom,
    ), iteration


def load_official_manager(spare_root: str):
    path = Path(spare_root).resolve() / "utils" / "online_budget_manager.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(
        "spare_gs_online_budget_manager", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OnlineBudgetManager


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--spare-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--grid-size", type=int, default=32)
    args = parser.parse_args(argv)
    gaussians, iteration = checkpoint_runtime_state(args.checkpoint)
    manager_class = load_official_manager(args.spare_root)
    manager = manager_class(
        grid_size=args.grid_size,
        warmup_iter=1000,
        device="cpu",
    )
    gradient = gaussians.xyz_gradient_accum / torch.clamp(
        gaussians.denom, min=1e-6)
    gradient[torch.isnan(gradient)] = 0.0
    gradient[torch.isinf(gradient)] = 0.0
    gradient_norm = torch.linalg.vector_norm(gradient, dim=-1).reshape(-1)
    with torch.no_grad():
        weight = manager.get_densify_weight(
            gaussians, iteration, grad_vars=gradient).reshape(-1)
    if gradient_norm.numel() != weight.numel():
        raise ValueError("official SPARE-GS returned an invalid weight count")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gaussian_index", "gradient_norm", "densify_weight"])
        for index, (grad, value) in enumerate(zip(
                gradient_norm.tolist(), weight.tolist())):
            writer.writerow([index, float(grad), float(value)])
    commit = subprocess.check_output(
        ["git", "-C", str(Path(args.spare_root).resolve()), "rev-parse", "HEAD"],
        text=True).strip()
    receipt = {
        "schema_version": "gaussaudit.spare_export.v1",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_iteration": iteration,
        "gaussian_count": int(weight.numel()),
        "spare_commit": commit,
        "grid_size": args.grid_size,
        "nonzero_gradient_count": int((gradient_norm > 0).sum()),
        "weight_min": float(weight.min()),
        "weight_max": float(weight.max()),
        "output": str(output.resolve()),
    }
    output.with_suffix(".receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

