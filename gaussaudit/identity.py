"""Content identities that prevent proposal/action confounding."""

from __future__ import annotations

from .io import hash_payload

OPERATIONS = {"clone", "split", "none"}


def normalize_indices(indices: list[int], gaussian_count: int | None = None) -> list[int]:
    if not isinstance(indices, list) or not indices:
        raise ValueError("candidate_indices must be a non-empty list")
    result: list[int] = []
    for position, value in enumerate(indices):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"candidate {position} is not an integer")
        if value < 0:
            raise ValueError(f"candidate {position} is negative")
        if gaussian_count is not None and value >= gaussian_count:
            raise ValueError(
                f"candidate {position}={value} is outside [0, {gaussian_count})")
        result.append(value)
    if len(result) != len(set(result)):
        raise ValueError("candidate_indices must be unique")
    return result


def action_identity(operation: str, indices: list[int]) -> str:
    """Hash realized parents, independent of proposal order or score.

    This is deliberately set-based: two ranking methods that produce the same
    final intervention are one action, not two independent proposals.
    """
    if operation not in OPERATIONS:
        raise ValueError(f"unsupported operation: {operation}")
    normalized = normalize_indices(indices)
    return hash_payload({
        "schema": "gaussaudit.action.v1",
        "operation": operation,
        "candidate_indices": sorted(normalized),
    })

