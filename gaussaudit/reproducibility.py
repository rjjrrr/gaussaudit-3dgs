"""Runtime-replicated risk certificates for nondeterministic 3DGS replay."""

from __future__ import annotations

from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean

from .calibration import calibrate_noise
from .identity import action_identity
from .io import hash_payload
from .schema import validate_proposal


def _branch_map(results, expected_branch):
    mapped = {}
    for payload in results:
        if payload.get("schema_version") != "graph_cda_replay.v1":
            raise ValueError("unsupported replay result")
        if payload.get("experiment_branch") != expected_branch:
            raise ValueError(f"expected {expected_branch} branch")
        seed = int(payload["rollout_seed"])
        if seed in mapped:
            raise ValueError(f"duplicate outer seed {seed}")
        mapped[seed] = payload
    return mapped


def _terminal_psnr(payload):
    return float(payload["metrics_after"]["psnr"])


def summarize_runtime_condition(label, replicates, minimum_replicates=2,
                                minimum_gain_db=0.0,
                                threshold_policy="max_drift"):
    """Build a conservative certificate over seed x runtime replicate units.

    Each replicate must contain separately executed no-op and direct branches.
    Identical no-op runs estimate the execution-noise floor.  Acceptance
    requires every realized action effect to exceed both the requested margin
    and the maximum observed same-seed no-op drift.
    """
    normalized = []
    for replicate in replicates:
        no_op = _branch_map(replicate["no_op"], "no_op")
        direct = _branch_map(replicate["direct"], "direct")
        if set(no_op) != set(direct):
            raise ValueError("no-op and direct seed sets differ")
        normalized.append({
            "replicate_id": str(replicate["replicate_id"]),
            "no_op": no_op,
            "direct": direct,
        })
    if not normalized:
        raise ValueError("at least one runtime replicate is required")
    seeds = sorted(normalized[0]["no_op"])
    if not seeds:
        raise ValueError("at least one outer seed is required")
    if any(sorted(item["no_op"]) != seeds for item in normalized):
        raise ValueError("runtime replicates use different outer seeds")

    per_replicate = []
    all_effects = []
    for item in normalized:
        effects = {
            str(seed): (
                _terminal_psnr(item["direct"][seed])
                - _terminal_psnr(item["no_op"][seed]))
            for seed in seeds
        }
        values = list(effects.values())
        all_effects.extend(values)
        per_replicate.append({
            "replicate_id": item["replicate_id"],
            "effects_by_seed_db": effects,
            "mean_effect_db": mean(values),
            "worst_effect_db": min(values),
            "positive_seed_count": sum(value > minimum_gain_db for value in values),
            "outer_seed_count": len(seeds),
        })

    no_op_drifts = []
    for left, right in combinations(normalized, 2):
        for seed in seeds:
            no_op_drifts.append({
                "left_replicate": left["replicate_id"],
                "right_replicate": right["replicate_id"],
                "seed": seed,
                "absolute_psnr_drift_db": abs(
                    _terminal_psnr(left["no_op"][seed])
                    - _terminal_psnr(right["no_op"][seed])),
            })
    drift_values = [
        item["absolute_psnr_drift_db"] for item in no_op_drifts]
    if drift_values:
        noise = calibrate_noise(drift_values)
    else:
        noise = {
            "sample_count": 0, "noise_drifts_db": [], "noise_mean_db": 0.0,
            "noise_std_db": 0.0, "old_max_threshold_db": 0.0,
            "uncertainty_threshold_db": 0.0,
        }
    drift_floor = noise["old_max_threshold_db"]
    if threshold_policy == "max_drift":
        selected_noise_threshold = drift_floor
    elif threshold_policy == "mean_plus_2std":
        selected_noise_threshold = noise["uncertainty_threshold_db"]
    else:
        raise ValueError("threshold_policy must be max_drift or mean_plus_2std")
    certified_margin = max(float(minimum_gain_db), selected_noise_threshold)
    enough_replicates = len(normalized) >= int(minimum_replicates)
    accepted = (
        enough_replicates
        and all(effect > certified_margin for effect in all_effects))
    mean_signs = [item["mean_effect_db"] > minimum_gain_db
                  for item in per_replicate]
    return {
        "schema_version": "gaussaudit.runtime_condition.v1",
        "condition": str(label),
        "statistical_unit": "outer seed nested in runtime replicate",
        "outer_seeds": seeds,
        "runtime_replicate_count": len(normalized),
        "minimum_runtime_replicates": int(minimum_replicates),
        "minimum_gain_db": float(minimum_gain_db),
        "empirical_no_op_drift_floor_db": drift_floor,
        "noise_mean_db": noise["noise_mean_db"],
        "noise_std_db": noise["noise_std_db"],
        "uncertainty_threshold_db": noise["uncertainty_threshold_db"],
        "max_drift_upper_bound_db": drift_floor,
        "threshold_policy": threshold_policy,
        "selected_noise_threshold_db": selected_noise_threshold,
        "certified_margin_db": certified_margin,
        "replicate_mean_sign_consistent": len(set(mean_signs)) == 1,
        "per_replicate": per_replicate,
        "no_op_drift_pairs": no_op_drifts,
        "mean_effect_db": mean(all_effects),
        "worst_effect_db": min(all_effects),
        "best_effect_db": max(all_effects),
        "accepted": accepted,
        "decision": "accept" if accepted else "abstain",
        "rejection_reasons": [
            reason for condition, reason in (
                (not enough_replicates, "insufficient_runtime_replicates"),
                (not all(effect > certified_margin for effect in all_effects),
                 "effect_not_above_empirical_runtime_drift"),
                (len(set(mean_signs)) != 1,
                 "replicate_mean_sign_reversal"),
            ) if condition],
    }


def summarize_schedule_robustness(conditions):
    """Require every registered execution condition to accept the action."""
    if not conditions:
        raise ValueError("at least one execution condition is required")
    accepted = all(condition["accepted"] for condition in conditions)
    return {
        "schema_version": "gaussaudit.schedule_robust_certificate.v1",
        "conditions": conditions,
        "accepted": accepted,
        "decision": "accept" if accepted else "abstain",
        "failed_conditions": [
            condition["condition"] for condition in conditions
            if not condition["accepted"]],
    }


def build_runtime_action_certificate(proposal_payload, runtime_certificate,
                                     *, operation):
    """Bind replicated terminal evidence to one immutable topology action."""
    proposal = validate_proposal(proposal_payload)
    if operation not in {"clone", "split"}:
        raise ValueError("operation must be clone or split")
    if runtime_certificate.get("schema_version") != (
            "gaussaudit.schedule_robust_certificate.v1"):
        raise ValueError("unsupported runtime certificate")
    accepted = bool(runtime_certificate.get("accepted"))
    certificate = {
        "schema_version": "gaussaudit.runtime_action_certificate.v1",
        "proposal_id": proposal["proposal_id"],
        "checkpoint": proposal["checkpoint"],
        "candidate_indices": proposal["candidate_indices"],
        "action_hashes": {
            operation: action_identity(operation, proposal["candidate_indices"])
        },
        "runtime_evidence": runtime_certificate,
        "decision": "accepted" if accepted else "abstain",
        "accepted_operation": operation if accepted else "none",
        "evaluated_operation": operation,
    }
    certificate["certificate_id"] = hash_payload(certificate)
    return certificate


def _expand_path(value):
    expanded = os.path.expandvars(value)
    if "$" in expanded or "%" in expanded:
        raise ValueError(f"unresolved environment variable: {value}")
    return Path(expanded).expanduser().resolve()


def _load_result_branch(root, branch):
    paths = sorted((root / branch).glob("seed_*/result.json"))
    if not paths:
        raise FileNotFoundError(f"no {branch} results under {root}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def summarize_runtime_manifest(manifest):
    """Resolve a versioned manifest into a schedule-robust certificate."""
    if manifest.get("schema_version") != "gaussaudit.runtime_replicate_manifest.v1":
        raise ValueError("unsupported runtime replicate manifest")
    conditions = []
    expected_proposal_id = manifest.get("proposal_id")
    for item in manifest.get("conditions", []):
        replicates = []
        for replicate in item.get("replicates", []):
            if expected_proposal_id is not None:
                control_path = replicate.get("direct_control")
                if not control_path:
                    raise ValueError(
                        "action-bound runtime replicate requires direct_control")
                control = json.loads(
                    _expand_path(control_path).read_text(encoding="utf-8"))
                observed_proposal_id = (
                    control.get("configuration", {}).get("proposal_id"))
                if observed_proposal_id != expected_proposal_id:
                    raise ValueError(
                        "direct control proposal_id does not match manifest")
            has_shared_root = "root" in replicate
            has_split_roots = (
                "no_op_root" in replicate and "direct_root" in replicate)
            if has_shared_root == has_split_roots:
                raise ValueError(
                    "each runtime replicate requires either root or both "
                    "no_op_root and direct_root")
            if has_shared_root:
                no_op_root = direct_root = _expand_path(replicate["root"])
            else:
                # A frozen no-op is independent of action budget. Supporting
                # split roots lets dose-response experiments reuse that exact
                # control instead of wasting GPU time rerunning it.
                no_op_root = _expand_path(replicate["no_op_root"])
                direct_root = _expand_path(replicate["direct_root"])
            replicates.append({
                "replicate_id": replicate["replicate_id"],
                "no_op": _load_result_branch(no_op_root, "no_op"),
                "direct": _load_result_branch(direct_root, "direct"),
            })
        conditions.append(summarize_runtime_condition(
            item["name"], replicates,
            minimum_replicates=manifest.get("minimum_runtime_replicates", 2),
            minimum_gain_db=manifest.get("minimum_gain_db", 0.0),
            threshold_policy=manifest.get("threshold_policy", "max_drift")))
    return summarize_schedule_robustness(conditions)


def runtime_markdown(certificate):
    """Render a compact, claim-bounded runtime certificate table."""
    lines = [
        "# Runtime-replicated schedule-robust certificate",
        "",
        "| Condition | Replicates | Mean effect | Worst effect | Noise threshold | Policy | Mean sign stable | Decision |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for condition in certificate["conditions"]:
        lines.append(
            f"| {condition['condition']} | "
            f"{condition['runtime_replicate_count']} | "
            f"{condition['mean_effect_db']:+.6f} dB | "
            f"{condition['worst_effect_db']:+.6f} dB | "
            f"{condition['selected_noise_threshold_db']:.6f} dB | "
            f"{condition['threshold_policy']} | "
            f"{'yes' if condition['replicate_mean_sign_consistent'] else 'no'} | "
            f"{condition['decision']} |")
    lines.extend([
        "",
        f"Final decision: **{certificate['decision']}**.",
        "",
        ("Outer horizons from one process are correlated. Runtime replicates "
         "and outer camera seeds are retained as explicit nested units."),
        "",
    ])
    return "\n".join(lines)
