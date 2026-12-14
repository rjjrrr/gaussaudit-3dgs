"""Milestone-aware early rejection for counterfactual audit rollouts."""

from __future__ import annotations

import math
import statistics
from typing import Any


ACCEPT_CANDIDATE = "ACCEPT_CANDIDATE"
REJECT_CANDIDATE = "REJECT_CANDIDATE"
INCONCLUSIVE = "INCONCLUSIVE"


def adaptive_decision_trace(
    milestones: list[dict[str, Any]], *, consecutive_required: int = 2,
) -> dict[str, Any]:
    """Evaluate a registered horizon curve without granting early acceptance.

    ``delta_quality`` is the mean paired action effect across the registered
    outer seed x runtime replicate units.  Each horizon carries its own
    no-op noise floor.  Two consecutive effects below the negative floor
    trigger early rejection.  Two consecutive positive effects only mark an
    accept candidate; the final runtime certificate remains mandatory.
    """
    if consecutive_required <= 0:
        raise ValueError("consecutive_required must be positive")
    if not milestones:
        raise ValueError("at least one milestone is required")
    previous_step = 0
    negative_streak = positive_streak = 0
    trace = []
    rejected_at = None
    for row in milestones:
        step = row.get("step")
        delta = row.get("delta_quality")
        noise = row.get("noise_floor")
        if (isinstance(step, bool) or not isinstance(step, int)
                or step <= previous_step):
            raise ValueError("milestone steps must be positive and increasing")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in (delta, noise)):
            raise ValueError("delta_quality and noise_floor must be finite")
        delta, noise = float(delta), float(noise)
        if noise < 0:
            raise ValueError("noise_floor must be non-negative")
        negative_streak = negative_streak + 1 if delta < -noise else 0
        positive_streak = positive_streak + 1 if delta > noise else 0
        if negative_streak >= consecutive_required:
            status = REJECT_CANDIDATE
            rejected_at = step
        elif positive_streak >= consecutive_required:
            status = ACCEPT_CANDIDATE
        else:
            status = INCONCLUSIVE
        trace.append({
            "step": step,
            "delta_quality": delta,
            "noise_floor": noise,
            "negative_streak": negative_streak,
            "positive_streak": positive_streak,
            "status": status,
        })
        previous_step = step
        if rejected_at is not None:
            break
    final_step = int(milestones[-1]["step"])
    evaluated_step = rejected_at or final_step
    return {
        "schema_version": "gaussaudit.adaptive_trace.v1",
        "consecutive_required": consecutive_required,
        "trace": trace,
        "early_rejected": rejected_at is not None and rejected_at < final_step,
        "rejected_at_step": rejected_at,
        "planned_steps": final_step,
        "evaluated_steps": evaluated_step,
        "saved_step_ratio": (final_step - evaluated_step) / final_step,
        "final_status": trace[-1]["status"],
    }


def horizon_evidence_from_replicates(
    replicates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, float]]:
    """Build per-milestone paired means and runtime no-op drift floors."""
    if len(replicates) < 2:
        raise ValueError("adaptive calibration requires two runtime replicates")
    normalized = []
    for replicate in replicates:
        no_op = {int(row["rollout_seed"]): row for row in replicate["no_op"]}
        direct = {int(row["rollout_seed"]): row for row in replicate["direct"]}
        if not no_op or set(no_op) != set(direct):
            raise ValueError("paired adaptive seeds differ")
        normalized.append((str(replicate["replicate_id"]), no_op, direct))
    seeds = sorted(normalized[0][1])
    if any(sorted(no_op) != seeds for _, no_op, _ in normalized):
        raise ValueError("adaptive replicates use different seeds")

    def timeline(payload):
        result = {}
        for item in payload.get("horizon_metrics", []):
            step = int(item["step"])
            if step in result:
                raise ValueError("duplicate horizon metric")
            result[step] = item
        return result

    timelines = []
    for replicate_id, no_op, direct in normalized:
        timelines.append((
            replicate_id,
            {seed: timeline(no_op[seed]) for seed in seeds},
            {seed: timeline(direct[seed]) for seed in seeds},
        ))
    steps = sorted(timelines[0][1][seeds[0]])
    steps = [step for step in steps if step > 0]
    if not steps:
        raise ValueError("adaptive replay has no positive milestones")
    for _, no_op, direct in timelines:
        for seed in seeds:
            if sorted(step for step in no_op[seed] if step > 0) != steps:
                raise ValueError("no-op milestone coverage differs")
            if sorted(step for step in direct[seed] if step > 0) != steps:
                raise ValueError("direct milestone coverage differs")

    rows, seconds_by_step = [], {}
    for step in steps:
        effects = []
        for _, no_op, direct in timelines:
            for seed in seeds:
                effects.append(
                    float(direct[seed][step]["metrics"]["psnr"])
                    - float(no_op[seed][step]["metrics"]["psnr"]))
        drifts = []
        for left in range(len(timelines)):
            for right in range(left + 1, len(timelines)):
                for seed in seeds:
                    drifts.append(abs(
                        float(timelines[left][1][seed][step]["metrics"]["psnr"])
                        - float(timelines[right][1][seed][step]["metrics"]["psnr"])))
        rows.append({
            "step": step,
            "delta_quality": statistics.fmean(effects),
            "worst_delta_quality": min(effects),
            "noise_floor": max(drifts, default=0.0),
            "effects_db": effects,
            "no_op_drifts_db": drifts,
        })
        seconds_by_step[step] = sum(
            float(direct[seed][step].get("training_seconds", 0.0))
            for _, _, direct in timelines for seed in seeds)
    return rows, seconds_by_step


def summarize_adaptive_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    if not traces:
        raise ValueError("at least one adaptive trace is required")
    planned = sum(int(row["planned_steps"]) for row in traces)
    evaluated = sum(int(row["evaluated_steps"]) for row in traces)
    saved_seconds = sum(float(row.get("estimated_gpu_seconds_saved", 0.0))
                        for row in traces)
    planned_seconds = sum(float(row.get("planned_gpu_seconds", 0.0))
                          for row in traces)
    return {
        "schema_version": "gaussaudit.adaptive_audit_report.v1",
        "audit_count": len(traces),
        "early_rejection_count": sum(bool(row["early_rejected"]) for row in traces),
        "planned_steps": planned,
        "evaluated_steps": evaluated,
        "saved_step_ratio": (planned - evaluated) / planned,
        "planned_gpu_seconds": planned_seconds,
        "estimated_gpu_seconds_saved": saved_seconds,
        "estimated_gpu_time_saved_ratio": (
            saved_seconds / planned_seconds if planned_seconds else 0.0),
        "audits": traces,
    }
