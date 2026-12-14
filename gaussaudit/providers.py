"""Proposal providers, including a faithful adapter for SPARE-GS runtime state."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from .schema import validate_proposal


def _rank(scores: list[float], budget: int) -> list[int]:
    if budget <= 0 or budget > len(scores):
        raise ValueError("budget must be in [1, gaussian_count]")
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:budget]


def proposal_from_scores(
    *,
    provider: str,
    provider_commit: str,
    checkpoint_sha256: str,
    checkpoint_iteration: int,
    scores: list[float],
    budget: int,
    seed: int,
    operation: str = "clone",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ranked = _rank([float(value) for value in scores], budget)
    return validate_proposal({
        "schema_version": "gaussaudit.proposal.v1",
        "provider": provider,
        "provider_commit": provider_commit,
        "checkpoint": {
            "sha256": checkpoint_sha256,
            "iteration": checkpoint_iteration,
            "gaussian_count": len(scores),
        },
        "candidate_indices": ranked,
        "candidate_scores": [float(scores[index]) for index in ranked],
        "recommended_operation": operation,
        "seed": seed,
        "config": config or {},
    })


def gradient_proposal(**kwargs: Any) -> dict[str, Any]:
    kwargs["provider"] = kwargs.get("provider", "gradient")
    return proposal_from_scores(**kwargs)


def random_proposal(
    *,
    provider_commit: str,
    checkpoint_sha256: str,
    checkpoint_iteration: int,
    gaussian_count: int,
    budget: int,
    seed: int,
    operation: str = "clone",
) -> dict[str, Any]:
    if budget <= 0 or budget > gaussian_count:
        raise ValueError("budget must be in [1, gaussian_count]")
    generator = random.Random(seed)
    indices = generator.sample(range(gaussian_count), budget)
    scores = [float(budget - rank) for rank in range(budget)]
    return validate_proposal({
        "schema_version": "gaussaudit.proposal.v1",
        "provider": "random",
        "provider_commit": provider_commit,
        "checkpoint": {
            "sha256": checkpoint_sha256,
            "iteration": checkpoint_iteration,
            "gaussian_count": gaussian_count,
        },
        "candidate_indices": indices,
        "candidate_scores": scores,
        "recommended_operation": operation,
        "seed": seed,
        "config": {},
    })


def external_ranked_proposal(
    *,
    payload: dict[str, Any],
    provider: str,
    provider_commit: str,
    checkpoint_sha256: str,
    checkpoint_iteration: int,
    gaussian_count: int,
    budget: int,
    seed: int,
    operation: str = "clone",
) -> dict[str, Any]:
    """Import an existing provider ranking without changing its parent set."""
    indices = payload.get("candidate_indices")
    if not isinstance(indices, list) or len(indices) < budget:
        raise ValueError("external ranking has fewer candidates than budget")
    selected = indices[:budget]
    scores = payload.get("candidate_scores")
    if scores is not None:
        if not isinstance(scores, list) or len(scores) < budget:
            raise ValueError("external candidate_scores do not cover budget")
        scores = scores[:budget]
    proposal = {
        "schema_version": "gaussaudit.proposal.v1",
        "provider": provider,
        "provider_commit": provider_commit,
        "checkpoint": {
            "sha256": checkpoint_sha256,
            "iteration": checkpoint_iteration,
            "gaussian_count": gaussian_count,
        },
        "candidate_indices": selected,
        "recommended_operation": operation,
        "seed": seed,
        "config": {
            "imported_schema": payload.get("schema_version", "unspecified"),
            "proposal_preserving": True,
        },
    }
    if scores is not None:
        proposal["candidate_scores"] = scores
    return validate_proposal(proposal)


def spare_runtime_proposal(
    *,
    provider_commit: str,
    checkpoint_sha256: str,
    checkpoint_iteration: int,
    densify_weight: list[float],
    gradient_norm: list[float],
    budget: int,
    seed: int,
    operation: str = "clone",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank the exact soft-gated quantity used by official SPARE-GS.

    Official ``OnlineBudgetManager.get_densify_weight`` returns one weight per
    Gaussian. SPARE-GS applies that weight to the native gradient before its
    densification threshold. Ranking ``gradient_norm * densify_weight`` keeps
    that real provider decision intact; GaussAudit does not reimplement or
    claim the regional-budget method.
    """
    if len(densify_weight) != len(gradient_norm):
        raise ValueError("densify_weight and gradient_norm lengths differ")
    scores = [
        max(0.0, float(weight)) * max(0.0, float(gradient))
        for weight, gradient in zip(densify_weight, gradient_norm)
    ]
    return proposal_from_scores(
        provider="SPARE-GS.online_budget_manager",
        provider_commit=provider_commit,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_iteration=checkpoint_iteration,
        scores=scores,
        budget=budget,
        seed=seed,
        operation=operation,
        config=config or {"score": "gradient_norm*density_weight"},
    )


def read_numeric_column(path: str, column: str) -> list[float]:
    """Read a portable CSV exported by a provider's training process."""
    with open(Path(path), newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or column not in rows[0]:
        raise ValueError(f"CSV has no rows or column {column!r}")
    return [float(row[column]) for row in rows]
