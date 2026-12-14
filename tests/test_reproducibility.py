import json

import pytest

from gaussaudit.reproducibility import (
    build_runtime_action_certificate, summarize_runtime_condition,
    summarize_runtime_manifest,
    summarize_schedule_robustness)


def result(branch, seed, psnr):
    return {
        "schema_version": "graph_cda_replay.v1",
        "experiment_branch": branch,
        "rollout_seed": seed,
        "metrics_after": {"psnr": psnr},
    }


def replicate(name, no_op_values, direct_values):
    return {
        "replicate_id": name,
        "no_op": [result("no_op", seed, value)
                  for seed, value in enumerate(no_op_values)],
        "direct": [result("direct", seed, value)
                   for seed, value in enumerate(direct_values)],
    }


def test_accepts_only_effect_above_replicated_noop_drift():
    condition = summarize_runtime_condition("stable", [
        replicate("r1", [10.0, 10.0], [11.0, 11.0]),
        replicate("r2", [10.1, 9.9], [11.1, 10.9]),
    ])
    assert abs(condition["empirical_no_op_drift_floor_db"] - 0.1) < 1e-12
    assert condition["accepted"]


def test_rejects_sign_reversal_and_schedule_certificate_propagates():
    unstable = summarize_runtime_condition("unstable", [
        replicate("r1", [10.0], [11.0]),
        replicate("r2", [10.0], [9.0]),
    ])
    assert not unstable["replicate_mean_sign_consistent"]
    assert "replicate_mean_sign_reversal" in unstable["rejection_reasons"]
    certificate = summarize_schedule_robustness([unstable])
    assert certificate["decision"] == "abstain"


def test_single_runtime_replicate_is_insufficient():
    condition = summarize_runtime_condition(
        "single", [replicate("r1", [10.0], [12.0])],
        minimum_replicates=2)
    assert not condition["accepted"]
    assert "insufficient_runtime_replicates" in condition["rejection_reasons"]


def test_uncertainty_threshold_is_opt_in_and_reported():
    replicates = [
        {"replicate_id": "r1",
         "no_op": [result("no_op", 1, 20.0)],
         "direct": [result("direct", 1, 20.03)]},
        {"replicate_id": "r2",
         "no_op": [result("no_op", 1, 20.01)],
         "direct": [result("direct", 1, 20.04)]},
    ]
    condition = summarize_runtime_condition(
        "test", replicates, threshold_policy="mean_plus_2std")
    assert condition["threshold_policy"] == "mean_plus_2std"
    assert condition["selected_noise_threshold_db"] == pytest.approx(0.01)
    assert condition["accepted"] is True


def test_manifest_supports_frozen_noop_control_reuse(tmp_path):
    def write_branch(root, branch, values):
        for seed, value in enumerate(values):
            target = root / branch / f"seed_{seed}" / "result.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result(branch, seed, value)))

    replicates = []
    for name, no_op, direct in (
            ("r1", [10.0, 10.0], [10.5, 10.5]),
            ("r2", [10.1, 9.9], [10.6, 10.4])):
        no_op_root = tmp_path / name / "frozen_control"
        direct_root = tmp_path / name / "new_action"
        write_branch(no_op_root, "no_op", no_op)
        write_branch(direct_root, "direct", direct)
        replicates.append({
            "replicate_id": name,
            "no_op_root": str(no_op_root),
            "direct_root": str(direct_root),
        })
    certificate = summarize_runtime_manifest({
        "schema_version": "gaussaudit.runtime_replicate_manifest.v1",
        "minimum_runtime_replicates": 2,
        "conditions": [{"name": "control_reuse", "replicates": replicates}],
    })
    assert certificate["decision"] == "accept"


def test_manifest_rejects_ambiguous_or_incomplete_roots():
    base = {
        "schema_version": "gaussaudit.runtime_replicate_manifest.v1",
        "conditions": [{"name": "invalid", "replicates": []}],
    }
    for replicate in (
            {"replicate_id": "r1", "no_op_root": "missing"},
            {"replicate_id": "r1", "root": "x",
             "no_op_root": "y", "direct_root": "z"}):
        base["conditions"][0]["replicates"] = [replicate]
        with pytest.raises(ValueError, match="either root"):
            summarize_runtime_manifest(base)


def test_runtime_action_certificate_is_action_bound():
    from gaussaudit.schema import validate_proposal

    proposal = validate_proposal({
        "schema_version": "gaussaudit.proposal.v1",
        "provider": "fixture",
        "provider_commit": "abc",
        "checkpoint": {"sha256": "a" * 64, "iteration": 1,
                       "gaussian_count": 4},
        "candidate_indices": [1, 3],
        "candidate_scores": [2.0, 1.0],
        "recommended_operation": "clone",
        "seed": 7,
        "config": {},
    })
    runtime = summarize_schedule_robustness([
        summarize_runtime_condition("stable", [
            replicate("r1", [10.0], [11.0]),
            replicate("r2", [10.0], [11.0]),
        ])])
    certificate = build_runtime_action_certificate(
        proposal, runtime, operation="clone")
    assert certificate["decision"] == "accepted"
    assert certificate["proposal_id"] == proposal["proposal_id"]
    assert certificate["accepted_operation"] == "clone"


def test_action_bound_manifest_rejects_unbound_direct_results(tmp_path):
    root = tmp_path / "results"
    with pytest.raises(ValueError, match="direct_control"):
        summarize_runtime_manifest({
            "schema_version": "gaussaudit.runtime_replicate_manifest.v1",
            "proposal_id": "expected",
            "conditions": [{
                "name": "unbound",
                "replicates": [{"replicate_id": "r1", "root": str(root)}],
            }],
        })
