import pytest

from gaussaudit.adaptive import (
    ACCEPT_CANDIDATE, INCONCLUSIVE, REJECT_CANDIDATE,
    adaptive_decision_trace, summarize_adaptive_traces)


def test_two_consecutive_negative_milestones_reject_early():
    trace = adaptive_decision_trace([
        {"step": 100, "delta_quality": -0.02, "noise_floor": 0.01},
        {"step": 250, "delta_quality": -0.03, "noise_floor": 0.01},
        {"step": 500, "delta_quality": 0.5, "noise_floor": 0.01},
    ])
    assert [row["status"] for row in trace["trace"]] == [
        INCONCLUSIVE, REJECT_CANDIDATE]
    assert trace["rejected_at_step"] == 250
    assert trace["saved_step_ratio"] == pytest.approx(0.5)


def test_positive_candidate_never_early_accepts():
    trace = adaptive_decision_trace([
        {"step": 100, "delta_quality": 0.02, "noise_floor": 0.01},
        {"step": 250, "delta_quality": 0.03, "noise_floor": 0.01},
        {"step": 500, "delta_quality": 0.04, "noise_floor": 0.01},
    ])
    assert trace["trace"][1]["status"] == ACCEPT_CANDIDATE
    assert trace["evaluated_steps"] == 500
    assert trace["early_rejected"] is False


def test_noise_band_resets_streaks():
    trace = adaptive_decision_trace([
        {"step": 100, "delta_quality": -0.02, "noise_floor": 0.01},
        {"step": 250, "delta_quality": 0.0, "noise_floor": 0.01},
        {"step": 500, "delta_quality": -0.02, "noise_floor": 0.01},
    ])
    assert trace["final_status"] == INCONCLUSIVE


def test_adaptive_summary_reports_savings():
    first = adaptive_decision_trace([
        {"step": 100, "delta_quality": -0.02, "noise_floor": 0.01},
        {"step": 250, "delta_quality": -0.03, "noise_floor": 0.01},
        {"step": 1000, "delta_quality": -0.04, "noise_floor": 0.01},
    ])
    first.update({"planned_gpu_seconds": 100.0,
                  "estimated_gpu_seconds_saved": 70.0})
    second = adaptive_decision_trace([
        {"step": 100, "delta_quality": 0.0, "noise_floor": 0.01},
        {"step": 1000, "delta_quality": 0.0, "noise_floor": 0.01},
    ])
    second.update({"planned_gpu_seconds": 100.0,
                   "estimated_gpu_seconds_saved": 0.0})
    summary = summarize_adaptive_traces([first, second])
    assert summary["early_rejection_count"] == 1
    assert summary["estimated_gpu_time_saved_ratio"] == pytest.approx(0.35)
