"""Risk-aware aggregation of process-isolated counterfactual trajectories."""

from __future__ import annotations

import math
import statistics
from typing import Any

from .identity import action_identity
from .io import hash_payload
from .schema import validate_proposal


def build_certificate(
    proposal_payload: dict[str, Any],
    observations: list[dict[str, Any]],
    *,
    minimum_gain_db: float = 0.0,
    required_outer_runs: int = 3,
) -> dict[str, Any]:
    proposal = validate_proposal(proposal_payload)
    if required_outer_runs <= 0:
        raise ValueError("required_outer_runs must be positive")
    if not math.isfinite(float(minimum_gain_db)):
        raise ValueError("minimum_gain_db must be finite")

    by_operation: dict[str, dict[int, float]] = {"clone": {}, "split": {}}
    for row in observations:
        if not isinstance(row, dict):
            raise ValueError("each observation must be an object")
        operation = row.get("operation")
        if operation not in by_operation:
            raise ValueError(f"unsupported observation operation: {operation}")
        outer_run = row.get("outer_run")
        gain = row.get("psnr_gain_db")
        if isinstance(outer_run, bool) or not isinstance(outer_run, int) or outer_run < 0:
            raise ValueError("outer_run must be a non-negative integer")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(float(gain)):
            raise ValueError("psnr_gain_db must be finite")
        if outer_run in by_operation[operation]:
            raise ValueError("duplicate operation/outer_run observation")
        by_operation[operation][outer_run] = float(gain)

    operation_summary: dict[str, Any] = {}
    eligible: list[tuple[float, str]] = []
    for operation, values_by_run in by_operation.items():
        ordered = [values_by_run[key] for key in sorted(values_by_run)]
        complete = len(ordered) >= required_outer_runs
        mean = statistics.fmean(ordered) if ordered else None
        worst = min(ordered) if ordered else None
        safe = bool(
            complete and worst is not None and worst > float(minimum_gain_db))
        operation_summary[operation] = {
            "outer_run_count": len(ordered),
            "mean_psnr_gain_db": mean,
            "worst_psnr_gain_db": worst,
            "all_above_margin": safe,
            "gains_db": ordered,
        }
        if safe:
            eligible.append((float(mean), operation))
    accepted_operation = max(eligible)[1] if eligible else "none"
    decision = "accepted" if accepted_operation != "none" else "abstain"
    certificate = {
        "schema_version": "gaussaudit.certificate.v1",
        "proposal_id": proposal["proposal_id"],
        "checkpoint": proposal["checkpoint"],
        "candidate_indices": proposal["candidate_indices"],
        "action_hashes": {
            operation: action_identity(operation, proposal["candidate_indices"])
            for operation in ("clone", "split")
        },
        "minimum_gain_db": float(minimum_gain_db),
        "required_outer_runs": int(required_outer_runs),
        "operations": operation_summary,
        "decision": decision,
        "accepted_operation": accepted_operation,
    }
    certificate["certificate_id"] = hash_payload(certificate)
    return certificate


def validate_certificate(
    certificate: dict[str, Any],
    *,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    if certificate.get("schema_version") not in {
            "gaussaudit.certificate.v1",
            "gaussaudit.multihorizon_certificate.v1",
            "gaussaudit.runtime_action_certificate.v1"}:
        raise ValueError("unsupported certificate schema")
    stored_id = certificate.get("certificate_id")
    body = dict(certificate)
    body.pop("certificate_id", None)
    if stored_id != hash_payload(body):
        raise ValueError("certificate content hash is invalid")
    if certificate.get("checkpoint", {}).get("sha256") != checkpoint_sha256:
        raise ValueError("certificate checkpoint SHA256 does not match source")
    operation = certificate.get("accepted_operation")
    if operation not in {"clone", "split", "none"}:
        raise ValueError("certificate accepted_operation is invalid")
    if (certificate.get("decision") == "accepted") != (operation != "none"):
        raise ValueError("certificate decision and accepted_operation disagree")
    if operation != "none":
        expected = action_identity(operation, certificate["candidate_indices"])
        if certificate.get("action_hashes", {}).get(operation) != expected:
            raise ValueError("certificate action identity is invalid")
    return certificate
