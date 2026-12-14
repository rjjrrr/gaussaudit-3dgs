"""Successive multi-horizon gate for delayed densification reversals."""

from __future__ import annotations

import math
import statistics
from typing import Any

from .identity import action_identity
from .io import hash_payload
from .schema import validate_proposal


def build_multihorizon_certificate(
    proposal_payload: dict[str, Any],
    horizon_evidence: dict[int, list[float]],
    *,
    operation: str,
    minimum_gain_db: float = 0.0,
    required_outer_runs: int = 3,
) -> dict[str, Any]:
    """Accept only when every independent run clears every planned horizon."""
    proposal = validate_proposal(proposal_payload)
    if operation not in {"clone", "split"}:
        raise ValueError("operation must be clone or split")
    if not horizon_evidence:
        raise ValueError("at least one horizon is required")
    if required_outer_runs <= 0:
        raise ValueError("required_outer_runs must be positive")
    summaries = []
    failed_at = None
    for horizon in sorted(horizon_evidence):
        if isinstance(horizon, bool) or int(horizon) <= 0:
            raise ValueError("horizons must be positive integers")
        values = horizon_evidence[horizon]
        if not isinstance(values, list):
            raise ValueError("horizon evidence must be a list")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in values):
            raise ValueError("horizon gains must be finite numbers")
        gains = [float(value) for value in values]
        complete = len(gains) >= required_outer_runs
        worst = min(gains) if gains else None
        safe = bool(
            complete and worst is not None and worst > float(minimum_gain_db))
        if failed_at is None and not safe:
            failed_at = int(horizon)
        summaries.append({
            "horizon_steps": int(horizon),
            "outer_run_count": len(gains),
            "mean_psnr_delta_vs_no_op_db": (
                statistics.fmean(gains) if gains else None),
            "worst_psnr_delta_vs_no_op_db": worst,
            "all_above_margin": safe,
            "paired_gains_db": gains,
        })
    accepted = failed_at is None
    reversal = False
    if len(summaries) > 1:
        reversal = (
            summaries[0]["mean_psnr_delta_vs_no_op_db"] is not None
            and summaries[0]["mean_psnr_delta_vs_no_op_db"] > minimum_gain_db
            and any(
                row["mean_psnr_delta_vs_no_op_db"] is not None
                and row["mean_psnr_delta_vs_no_op_db"] <= minimum_gain_db
                for row in summaries[1:]))
    certificate = {
        "schema_version": "gaussaudit.multihorizon_certificate.v1",
        "proposal_id": proposal["proposal_id"],
        "checkpoint": proposal["checkpoint"],
        "candidate_indices": proposal["candidate_indices"],
        "action_hashes": {
            operation: action_identity(operation, proposal["candidate_indices"])
        },
        "minimum_gain_db": float(minimum_gain_db),
        "required_outer_runs": int(required_outer_runs),
        "planned_horizons": [row["horizon_steps"] for row in summaries],
        "horizons": summaries,
        "horizon_reversal_detected": reversal,
        "failed_at_horizon": failed_at,
        "decision": "accepted" if accepted else "abstain",
        "accepted_operation": operation if accepted else "none",
        "evaluated_operation": operation,
    }
    certificate["certificate_id"] = hash_payload(certificate)
    return certificate


def evidence_from_summaries(
    horizon_summaries: dict[int, dict[str, Any]],
    *,
    scene: str,
    comparison: str,
    metric: str = "psnr",
) -> dict[int, list[float]]:
    evidence = {}
    for horizon, summary in horizon_summaries.items():
        matches = [
            row for row in summary.get("paired_comparisons", [])
            if row.get("scene") == scene
            and row.get("comparison") == comparison]
        if len(matches) != 1:
            raise ValueError(
                f"horizon {horizon} has {len(matches)} matching comparisons")
        metric_payload = matches[0].get("metric_delta", {}).get(metric, {})
        values = metric_payload.get("values")
        if not isinstance(values, list):
            raise ValueError(f"horizon {horizon} lacks paired {metric} values")
        evidence[int(horizon)] = [float(value) for value in values]
    return evidence

