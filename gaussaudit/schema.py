"""Strict proposal and decision-certificate schemas without heavy dependencies."""

from __future__ import annotations

import math
from typing import Any

from .identity import normalize_indices
from .io import hash_payload


def _nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def validate_proposal(
    payload: Any,
    *,
    expected_checkpoint_sha256: str | None = None,
    expected_iteration: int | None = None,
    expected_gaussian_count: int | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("proposal must be a JSON object")
    if payload.get("schema_version") != "gaussaudit.proposal.v1":
        raise ValueError("schema_version must be gaussaudit.proposal.v1")
    provider = _nonempty_text(payload.get("provider"), "provider")
    provider_commit = _nonempty_text(
        payload.get("provider_commit"), "provider_commit")
    checkpoint = payload.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be an object")
    sha256 = _nonempty_text(checkpoint.get("sha256"), "checkpoint.sha256")
    if len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256.lower()):
        raise ValueError("checkpoint.sha256 must be a 64-character hex digest")
    iteration = checkpoint.get("iteration")
    gaussian_count = checkpoint.get("gaussian_count")
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("checkpoint.iteration must be a non-negative integer")
    if (isinstance(gaussian_count, bool) or not isinstance(gaussian_count, int)
            or gaussian_count <= 0):
        raise ValueError("checkpoint.gaussian_count must be positive")
    indices = normalize_indices(
        payload.get("candidate_indices"), gaussian_count=gaussian_count)
    scores = payload.get("candidate_scores")
    if scores is not None:
        if not isinstance(scores, list) or len(scores) != len(indices):
            raise ValueError("candidate_scores must align with candidate_indices")
        if any(isinstance(x, bool) or not isinstance(x, (int, float))
               or not math.isfinite(float(x)) for x in scores):
            raise ValueError("candidate_scores must be finite numbers")
        scores = [float(value) for value in scores]
    operation = payload.get("recommended_operation", "clone")
    if operation not in {"clone", "split"}:
        raise ValueError("recommended_operation must be clone or split")
    seed = payload.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    if expected_checkpoint_sha256 and sha256.lower() != expected_checkpoint_sha256.lower():
        raise ValueError("proposal checkpoint SHA256 does not match source checkpoint")
    if expected_iteration is not None and iteration != expected_iteration:
        raise ValueError("proposal checkpoint iteration is stale")
    if expected_gaussian_count is not None and gaussian_count != expected_gaussian_count:
        raise ValueError("proposal Gaussian count does not match source checkpoint")

    normalized = {
        "schema_version": "gaussaudit.proposal.v1",
        "provider": provider,
        "provider_commit": provider_commit,
        "checkpoint": {
            "sha256": sha256.lower(),
            "iteration": iteration,
            "gaussian_count": gaussian_count,
        },
        "candidate_indices": indices,
        "recommended_operation": operation,
        "seed": seed,
        "config": payload.get("config", {}),
    }
    if scores is not None:
        normalized["candidate_scores"] = scores
    normalized["proposal_id"] = hash_payload(normalized)
    return normalized

