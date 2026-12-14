"""Uncertainty-aware calibration of runtime no-op drift."""

from __future__ import annotations

import math
import statistics
from typing import Any


def calibrate_noise(drifts: list[float]) -> dict[str, Any]:
    if not drifts:
        raise ValueError("at least one no-op drift is required")
    values = []
    for value in drifts:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or float(value) < 0):
            raise ValueError("noise drifts must be finite and non-negative")
        values.append(float(value))
    noise_mean = statistics.fmean(values)
    noise_std = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {
        "sample_count": len(values),
        "noise_drifts_db": values,
        "noise_mean_db": noise_mean,
        "noise_std_db": noise_std,
        "old_max_threshold_db": max(values),
        "uncertainty_threshold_db": noise_mean + 2.0 * noise_std,
    }


def compare_noise_thresholds(
    calibration: dict[str, Any], actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare risk decisions and transparent empirical error proxies.

    A false-accept proxy means an accepted action has at least one nonpositive
    measured effect. A false-reject proxy means every measured effect is
    positive but the threshold rejects it. These are descriptive labels over
    observed repeats, not population-level statistical ground truth.
    """
    old = float(calibration["old_max_threshold_db"])
    new = float(calibration["uncertainty_threshold_db"])
    rows = []
    for action in actions:
        effects = [float(value) for value in action["effects_db"]]
        if not effects or any(not math.isfinite(value) for value in effects):
            raise ValueError("each calibrated action needs finite effects")
        observed_positive = all(value > 0.0 for value in effects)
        old_accept = all(value > old for value in effects)
        new_accept = all(value > new for value in effects)
        rows.append({
            "action": str(action["action"]),
            "effect_count": len(effects),
            "mean_effect_db": statistics.fmean(effects),
            "worst_effect_db": min(effects),
            "all_observed_effects_positive": observed_positive,
            "old_decision": "accept" if old_accept else "abstain",
            "new_decision": "accept" if new_accept else "abstain",
            "old_false_accept_proxy": old_accept and not observed_positive,
            "old_false_reject_proxy": (not old_accept) and observed_positive,
            "new_false_accept_proxy": new_accept and not observed_positive,
            "new_false_reject_proxy": (not new_accept) and observed_positive,
        })
    return {
        "schema_version": "gaussaudit.noise_calibration_report.v1",
        "calibration": calibration,
        "error_definition": (
            "Empirical proxy over observed effects; not population ground truth."),
        "actions": rows,
        "old_false_accept_proxy_count": sum(
            row["old_false_accept_proxy"] for row in rows),
        "old_false_reject_proxy_count": sum(
            row["old_false_reject_proxy"] for row in rows),
        "new_false_accept_proxy_count": sum(
            row["new_false_accept_proxy"] for row in rows),
        "new_false_reject_proxy_count": sum(
            row["new_false_reject_proxy"] for row in rows),
        "decision_change_count": sum(
            row["old_decision"] != row["new_decision"] for row in rows),
    }
