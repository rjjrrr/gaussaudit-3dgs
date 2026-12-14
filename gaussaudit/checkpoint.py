"""Optional PyTorch checkpoint inspection and immutable Graphdeco writeback."""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path
from typing import Any

from .certificate import validate_certificate
from .io import hash_file, read_json


def inspect_checkpoint(path: str) -> dict[str, Any]:
    """Read Graphdeco checkpoint metadata without initializing CUDA."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, (tuple, list)) or len(payload) < 2:
        raise ValueError("expected a Graphdeco (capture, iteration) checkpoint")
    capture, iteration = payload[0], payload[1]
    if not isinstance(capture, (tuple, list)) or len(capture) < 12:
        raise ValueError("checkpoint capture has an unsupported layout")
    xyz = capture[1]
    if not hasattr(xyz, "shape") or len(xyz.shape) != 2 or xyz.shape[1] != 3:
        raise ValueError("checkpoint capture does not contain xyz [N,3]")
    return {
        "sha256": hash_file(path),
        "iteration": int(iteration),
        "gaussian_count": int(xyz.shape[0]),
    }


def _optimization_defaults(root: str):
    from arguments import OptimizationParams

    parser = argparse.ArgumentParser(add_help=False)
    group = OptimizationParams(parser)
    return group.extract(parser.parse_args([]))


def _infer_sh_degree(capture: Any) -> int:
    # DC contributes one coefficient; feature_rest contributes the remainder.
    rest_coefficients = int(capture[3].shape[1])
    coefficient_count = rest_coefficients + 1
    degree = round(coefficient_count ** 0.5 - 1)
    if (degree + 1) ** 2 != coefficient_count:
        raise ValueError("cannot infer spherical-harmonic degree from checkpoint")
    return int(degree)


def apply_certificate(
    *,
    graphdeco_root: str,
    checkpoint_path: str,
    certificate_path: str,
    output_path: str,
) -> dict[str, Any]:
    """Apply an accepted action to a new checkpoint, never in place.

    Graphdeco is loaded only inside this function. The public core therefore
    remains CPU-testable and does not redistribute Graphdeco source code.
    """
    import torch
    from torch import nn

    source = Path(checkpoint_path).resolve()
    output = Path(output_path).resolve()
    if source == output:
        raise ValueError("output checkpoint must differ from the source")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    root = str(Path(graphdeco_root).resolve())
    if not os.path.isfile(os.path.join(root, "scene", "gaussian_model.py")):
        raise ValueError("graphdeco_root does not contain scene/gaussian_model.py")
    if root not in sys.path:
        sys.path.insert(0, root)

    source_meta = inspect_checkpoint(str(source))
    certificate = validate_certificate(
        read_json(certificate_path),
        checkpoint_sha256=source_meta["sha256"])
    operation = certificate["accepted_operation"]
    if operation == "none":
        raise ValueError("certificate abstained; there is no action to apply")
    if certificate["checkpoint"]["iteration"] != source_meta["iteration"]:
        raise ValueError("certificate checkpoint iteration is stale")
    if certificate["checkpoint"]["gaussian_count"] != source_meta["gaussian_count"]:
        raise ValueError("certificate Gaussian count is stale")

    # Imports use the user's separately licensed Graphdeco checkout.
    from scene import GaussianModel
    from scene.gaussian_shadow import shadow_clone, shadow_split

    payload = torch.load(source, map_location="cuda", weights_only=False)
    capture, iteration = payload[0], int(payload[1])
    model = GaussianModel(_infer_sh_degree(capture), "default")
    # The official capture excludes exposure tensors while training_setup
    # constructs an exposure optimizer. A private placeholder is sufficient:
    # it is not part of the saved Gaussian capture and is never rendered here.
    model._exposure = nn.Parameter(
        torch.eye(3, 4, device="cuda")[None].requires_grad_(True))
    model.pretrained_exposures = None
    model.exposure_mapping = {}
    options = _optimization_defaults(root)
    model.restore(capture, options)

    before = int(model.get_xyz.shape[0])
    indices = certificate["candidate_indices"]
    if operation == "clone":
        shadow_clone(model, indices)
    else:
        shadow_split(model, indices)
    after = int(model.get_xyz.shape[0])
    expected = before + len(indices)
    if after != expected:
        raise AssertionError(
            f"topology mismatch: expected {expected} Gaussians, got {after}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save((model.capture(), iteration), temporary)
    # Reload before publication; a corrupt temporary never replaces output.
    verification = torch.load(temporary, map_location="cpu", weights_only=False)
    if int(verification[0][1].shape[0]) != after:
        temporary.unlink(missing_ok=True)
        raise AssertionError("written checkpoint failed topology verification")
    os.replace(temporary, output)
    if hash_file(source) != source_meta["sha256"]:
        raise AssertionError("source checkpoint changed during immutable apply")
    output_meta = inspect_checkpoint(str(output))
    return {
        "schema_version": "gaussaudit.apply.v1",
        "source_checkpoint": source_meta,
        "output_checkpoint": output_meta,
        "certificate_id": certificate["certificate_id"],
        "action_hash": certificate["action_hashes"][operation],
        "operation": operation,
        "parent_count": len(indices),
        "gaussian_count_before": before,
        "gaussian_count_after": after,
        "source_unchanged": True,
    }

