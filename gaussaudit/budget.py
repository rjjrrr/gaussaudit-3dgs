"""Resource-aware budget ladders layered on top of GaussAudit proposals.

This module never reranks provider candidates and never authorizes checkpoint
mutation.  It creates traceable prefixes of one frozen ranking, aggregates
measured quality/cost records, and recommends only actions that already carry
an accepted audit decision.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from .schema import validate_proposal


BUDGET_FIELDS = (
    "scene", "budget", "gaussian_increment", "psnr_gain", "ssim_gain",
    "lpips_gain", "memory_cost", "training_time", "accepted",
)


def proposal_budget_prefixes(
    proposal_payload: dict[str, Any], budgets: Iterable[int]
) -> list[dict[str, Any]]:
    """Create nested Top-K proposals without changing the provider ranking."""
    parent = validate_proposal(proposal_payload)
    normalized = []
    for value in budgets:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("budgets must be positive integers")
        normalized.append(value)
    if not normalized or normalized != sorted(set(normalized)):
        raise ValueError("budgets must be non-empty, unique and increasing")
    if normalized[-1] > len(parent["candidate_indices"]):
        raise ValueError("largest budget exceeds frozen proposal ranking")

    prefixes = []
    for budget in normalized:
        # The complete ranking is already a valid proposal. Returning it
        # unchanged preserves any runtime certificate bound to that exact
        # proposal_id; only strict prefixes need a derived identity.
        if budget == len(parent["candidate_indices"]):
            prefixes.append(parent)
            continue
        config = dict(parent.get("config", {}))
        config.update({
            "budget": budget,
            "parent_ranking_proposal_id": parent["proposal_id"],
            "proposal_preserving_prefix": True,
        })
        payload = {
            "schema_version": "gaussaudit.proposal.v1",
            "provider": parent["provider"],
            "provider_commit": parent["provider_commit"],
            "checkpoint": parent["checkpoint"],
            "candidate_indices": parent["candidate_indices"][:budget],
            "recommended_operation": parent["recommended_operation"],
            "seed": parent["seed"],
            "config": config,
        }
        if "candidate_scores" in parent:
            payload["candidate_scores"] = parent["candidate_scores"][:budget]
        prefixes.append(validate_proposal(payload))
    return prefixes


def replay_control_for_prefix(
    proposal_payload: dict[str, Any], *, checkpoint_path: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the thin compatibility payload consumed by Graphdeco replay.

    The external worker predates ``proposal.v1`` and reads ``audit_summary``
    plus ``local_packets``.  These payloads contain exactly one ranked packet
    whose indices are copied verbatim from the validated proposal.  The
    proposal identity remains embedded in the control summary.
    """
    proposal = validate_proposal(proposal_payload)
    indices = proposal["candidate_indices"]
    selection = {
        "schema_version": "shadow_candidates.v1",
        "packet_schema": "gaussaudit.proposal_prefix.v1",
        "checkpoint": str(checkpoint_path),
        "checkpoint_iteration": proposal["checkpoint"]["iteration"],
        "policy": "proposal_preserving_prefix",
        "packet_size": len(indices),
        "packet_count": 1,
        "candidate_indices": indices,
        "proposal_id": proposal["proposal_id"],
    }
    control = {
        "schema_version": "gaussaudit.direct_control.v1",
        "status": "frozen_direct_control",
        "accepted_packet_count": 0,
        "decisions": [],
        "configuration": {
            "checkpoint": str(checkpoint_path),
            "proposal_id": proposal["proposal_id"],
            "provider": proposal["provider"],
            "budget": len(indices),
            "operation": proposal["recommended_operation"],
            "control": "proposal-preserving direct action",
        },
    }
    return selection, control


def validate_budget_record(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize one measured budget result without inventing missing data."""
    if not isinstance(payload, dict):
        raise ValueError("budget record must be an object")
    scene = payload.get("scene")
    if not isinstance(scene, str) or not scene.strip():
        raise ValueError("scene must be non-empty text")
    budget = payload.get("budget")
    increment = payload.get("gaussian_increment")
    for name, value in (("budget", budget), ("gaussian_increment", increment)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if increment != budget:
        raise ValueError(
            "current clone/split actions require gaussian_increment == budget")

    normalized: dict[str, Any] = {
        "scene": scene.strip(),
        "budget": budget,
        "gaussian_increment": increment,
    }
    for name in (
            "psnr_gain", "ssim_gain", "lpips_gain", "memory_cost",
            "training_time"):
        value = payload.get(name)
        if value is None and name in {"ssim_gain", "lpips_gain"}:
            normalized[name] = None
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value))):
            raise ValueError(f"{name} must be finite or an allowed null metric")
        normalized[name] = float(value)
    if normalized["memory_cost"] < 0:
        raise ValueError("memory_cost must be non-negative")
    accepted = payload.get("accepted")
    if not isinstance(accepted, bool):
        raise ValueError("accepted must be boolean")
    normalized["accepted"] = accepted
    for name in (
            "proposal_id", "action_hash", "certificate_id", "runtime_replicates",
            "outer_seeds", "evidence_status"):
        if name in payload:
            normalized[name] = payload[name]
    return normalized


def validate_budget_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = [validate_budget_record(row) for row in records]
    if not normalized:
        raise ValueError("at least one budget record is required")
    identities = [(row["scene"], row["budget"]) for row in normalized]
    if len(identities) != len(set(identities)):
        raise ValueError("scene/budget records must be unique")
    return sorted(normalized, key=lambda row: (row["scene"], row["budget"]))


def _results_by_seed(rows: list[dict[str, Any]], branch: str) -> dict[int, dict[str, Any]]:
    mapped = {}
    for row in rows:
        if row.get("schema_version") != "graph_cda_replay.v1":
            raise ValueError("unsupported replay result")
        if row.get("experiment_branch") != branch:
            raise ValueError(f"expected {branch} replay branch")
        seed = int(row["rollout_seed"])
        if seed in mapped:
            raise ValueError("duplicate outer seed")
        mapped[seed] = row
    return mapped


def summarize_budget_replicates(
    *, scene: str, budget: int,
    decision_replicates: list[dict[str, Any]],
    quality_replicates: list[dict[str, Any]] | None = None,
    minimum_gain_db: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize paired decision evidence and extended quality/resource data.

    ``decision_replicates`` determine acceptance using terminal PSNR and the
    conservative max no-op drift rule.  ``quality_replicates`` may point to
    separate runs that measured LPIPS; they describe costs and secondary
    metrics but cannot override the primary decision.
    """
    if not decision_replicates:
        raise ValueError("at least one decision replicate is required")
    normalized = []
    for replicate in decision_replicates:
        no_op = _results_by_seed(replicate["no_op"], "no_op")
        direct = _results_by_seed(replicate["direct"], "direct")
        if set(no_op) != set(direct) or not no_op:
            raise ValueError("decision no-op/direct seeds differ or are empty")
        normalized.append((str(replicate["replicate_id"]), no_op, direct))
    seeds = sorted(normalized[0][1])
    if any(sorted(no_op) != seeds for _, no_op, _ in normalized):
        raise ValueError("decision replicates use different seeds")

    decision_effects = []
    per_replicate = []
    for replicate_id, no_op, direct in normalized:
        effects = []
        for seed in seeds:
            left = no_op[seed]
            right = direct[seed]
            if left.get("scene") != scene or right.get("scene") != scene:
                raise ValueError("replay scene does not match budget experiment")
            if int(right["gaussian_count_after_training"]) - int(
                    left["gaussian_count_after_training"]) != budget:
                raise ValueError("measured Gaussian increment does not match budget")
            if (left.get("replay_steps") != right.get("replay_steps")
                    or left.get("heldout_views") != right.get("heldout_views")):
                raise ValueError("paired replay configuration differs")
            effects.append(
                float(right["metrics_after"]["psnr"])
                - float(left["metrics_after"]["psnr"]))
        decision_effects.extend(effects)
        per_replicate.append({
            "replicate_id": replicate_id,
            "psnr_effects_db": effects,
            "mean_psnr_effect_db": statistics.fmean(effects),
            "worst_psnr_effect_db": min(effects),
        })

    drifts = []
    for left_index in range(len(normalized)):
        for right_index in range(left_index + 1, len(normalized)):
            for seed in seeds:
                drifts.append(abs(
                    float(normalized[left_index][1][seed]["metrics_after"]["psnr"])
                    - float(normalized[right_index][1][seed]["metrics_after"]["psnr"])))
    noise_floor = max(drifts, default=0.0)
    threshold = max(float(minimum_gain_db), noise_floor)
    accepted = len(normalized) >= 2 and all(
        effect > threshold for effect in decision_effects)

    quality_source = quality_replicates or decision_replicates
    quality = {name: [] for name in (
        "psnr", "ssim", "lpips", "memory", "time")}
    for replicate in quality_source:
        no_op = _results_by_seed(replicate["no_op"], "no_op")
        direct = _results_by_seed(replicate["direct"], "direct")
        if set(no_op) != set(direct) or sorted(no_op) != seeds:
            raise ValueError("quality replicate seeds differ")
        for seed in seeds:
            left, right = no_op[seed], direct[seed]
            if int(right["gaussian_count_after_training"]) - int(
                    left["gaussian_count_after_training"]) != budget:
                raise ValueError("quality Gaussian increment does not match budget")
            for metric in ("psnr", "ssim", "lpips"):
                try:
                    left_value = left["extended_quality"]["mean"][metric]
                    right_value = right["extended_quality"]["mean"][metric]
                except (KeyError, TypeError):
                    if metric == "lpips":
                        raise ValueError("quality replicate lacks LPIPS")
                    left_value = left["metrics_after"][metric]
                    right_value = right["metrics_after"][metric]
                quality[metric].append(float(right_value) - float(left_value))
            quality["memory"].append(
                float(right["resource"]["peak_memory_mb"])
                - float(left["resource"]["peak_memory_mb"]))
            quality["time"].append(
                float(right["resource"]["seconds"])
                - float(left["resource"]["seconds"]))

    record = validate_budget_record({
        "scene": scene,
        "budget": budget,
        "gaussian_increment": budget,
        "psnr_gain": statistics.fmean(quality["psnr"]),
        "ssim_gain": statistics.fmean(quality["ssim"]),
        "lpips_gain": statistics.fmean(quality["lpips"]),
        "memory_cost": statistics.fmean(quality["memory"]),
        "training_time": statistics.fmean(quality["time"]),
        "accepted": accepted,
        "runtime_replicates": len(normalized),
        "outer_seeds": seeds,
        "evidence_status": "measured",
    })
    evidence = {
        "scene": scene,
        "budget": budget,
        "decision_replicates": per_replicate,
        "decision_effects_db": decision_effects,
        "noise_drifts_db": drifts,
        "max_noise_drift_db": noise_floor,
        "certified_threshold_db": threshold,
        "worst_decision_effect_db": min(decision_effects),
        "quality_effects": quality,
        "decision": "accept" if accepted else "abstain",
    }
    return record, evidence


def pareto_frontier(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return accepted points not dominated in quality, memory and time."""
    rows = [row for row in validate_budget_records(records) if row["accepted"]]
    frontier = []
    for candidate in rows:
        dominated = any(
            other is not candidate
            and other["scene"] == candidate["scene"]
            and other["psnr_gain"] >= candidate["psnr_gain"]
            and other["memory_cost"] <= candidate["memory_cost"]
            and other["training_time"] <= candidate["training_time"]
            and (
                other["psnr_gain"] > candidate["psnr_gain"]
                or other["memory_cost"] < candidate["memory_cost"]
                or other["training_time"] < candidate["training_time"])
            for other in rows)
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=lambda row: (row["scene"], row["budget"]))


def select_budget(
    records: Iterable[dict[str, Any]], *, scene: str,
    maximum_memory_cost: float | None = None,
) -> dict[str, Any]:
    """Select maximum measured quality among safe Pareto points.

    Resource limits are hard constraints.  Ties prefer less memory, less time,
    then the smaller topology action.  No accepted feasible action yields an
    explicit abstention rather than a guessed budget.
    """
    frontier = [row for row in pareto_frontier(records) if row["scene"] == scene]
    if maximum_memory_cost is not None:
        if not math.isfinite(float(maximum_memory_cost)) or maximum_memory_cost < 0:
            raise ValueError("maximum_memory_cost must be finite and non-negative")
        frontier = [
            row for row in frontier
            if row["memory_cost"] <= float(maximum_memory_cost)]
    if not frontier:
        return {
            "scene": scene,
            "decision": "abstain",
            "selected_budget": None,
            "reason": "no_risk_accepted_budget_within_resource_limit",
        }
    selected = sorted(
        frontier,
        key=lambda row: (
            -row["psnr_gain"], row["memory_cost"], row["training_time"],
            row["budget"]))[0]
    return {
        "scene": scene,
        "decision": "select",
        "selected_budget": selected["budget"],
        "selected_record": selected,
        "pareto_budgets": [row["budget"] for row in frontier],
        "maximum_memory_cost": maximum_memory_cost,
    }


def write_budget_csv(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    rows = validate_budget_records(records)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BUDGET_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in BUDGET_FIELDS})


def budget_markdown(records: Iterable[dict[str, Any]]) -> str:
    rows = validate_budget_records(records)
    lines = [
        "| Budget | PSNR Gain | Memory | Time | Decision |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['budget']} | {row['psnr_gain']:+.6f} dB | "
            f"{row['memory_cost']:.1f} MiB | {row['training_time']:+.3f} s | "
            f"{'accept' if row['accepted'] else 'abstain'} |")
    return "\n".join(lines) + "\n"
