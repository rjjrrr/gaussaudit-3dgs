import pytest

from gaussaudit.multihorizon import (
    build_multihorizon_certificate, evidence_from_summaries)


def proposal():
    return {
        "schema_version": "gaussaudit.proposal.v1",
        "provider": "SPARE-GS.online_budget_manager",
        "provider_commit": "commit",
        "checkpoint": {
            "sha256": "4" * 64,
            "iteration": 3000,
            "gaussian_count": 10,
        },
        "candidate_indices": [1, 2],
        "recommended_operation": "clone",
        "seed": 3407,
        "config": {},
    }


def test_rejects_delayed_horizon_reversal():
    result = build_multihorizon_certificate(
        proposal(),
        {500: [0.1, 0.2, 0.3], 3000: [-0.1, -0.2, 0.1]},
        operation="clone",
    )
    assert result["decision"] == "abstain"
    assert result["failed_at_horizon"] == 3000
    assert result["horizon_reversal_detected"] is True


def test_accepts_only_complete_safe_horizons():
    result = build_multihorizon_certificate(
        proposal(),
        {500: [0.1, 0.2, 0.3], 3000: [0.05, 0.06, 0.07]},
        operation="clone",
    )
    assert result["accepted_operation"] == "clone"


def test_incomplete_late_horizon_abstains():
    result = build_multihorizon_certificate(
        proposal(),
        {500: [0.1, 0.2, 0.3], 3000: [0.05, 0.06]},
        operation="clone",
    )
    assert result["decision"] == "abstain"


def test_extracts_paired_values_by_scene():
    summary = {"paired_comparisons": [{
        "scene": "ship",
        "comparison": "direct_minus_no_op",
        "metric_delta": {"psnr": {"values": [0.1, -0.2, 0.3]}},
    }]}
    assert evidence_from_summaries(
        {500: summary}, scene="ship",
        comparison="direct_minus_no_op") == {500: [0.1, -0.2, 0.3]}


def test_missing_scene_is_rejected():
    with pytest.raises(ValueError, match="0 matching"):
        evidence_from_summaries(
            {500: {"paired_comparisons": []}},
            scene="ship", comparison="direct_minus_no_op")
