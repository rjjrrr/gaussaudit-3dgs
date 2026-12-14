import csv

import pytest

from gaussaudit.budget import (
    budget_markdown, pareto_frontier, proposal_budget_prefixes, select_budget,
    replay_control_for_prefix, summarize_budget_replicates,
    validate_budget_record, write_budget_csv)
from gaussaudit.providers import proposal_from_scores


def _proposal():
    return proposal_from_scores(
        provider="SPARE-GS.online_budget_manager", provider_commit="abc",
        checkpoint_sha256="a" * 64, checkpoint_iteration=10,
        scores=[0.5, 0.9, 0.1, 0.8], budget=4, seed=3407)


def _record(budget, psnr, memory, seconds, accepted=True):
    return {
        "scene": "bonsai", "budget": budget,
        "gaussian_increment": budget, "psnr_gain": psnr,
        "ssim_gain": psnr / 10, "lpips_gain": -psnr / 100,
        "memory_cost": memory, "training_time": seconds,
        "accepted": accepted,
    }


def test_budget_prefixes_preserve_ranking_and_lineage():
    parent = _proposal()
    rows = proposal_budget_prefixes(parent, [1, 2, 4])
    assert [len(row["candidate_indices"]) for row in rows] == [1, 2, 4]
    assert rows[1]["candidate_indices"] == parent["candidate_indices"][:2]
    assert rows[0]["config"]["parent_ranking_proposal_id"] == parent["proposal_id"]
    assert rows[-1]["proposal_id"] == parent["proposal_id"]
    assert len({row["proposal_id"] for row in rows}) == 3


def test_budget_prefixes_reject_non_nested_request():
    with pytest.raises(ValueError, match="increasing"):
        proposal_budget_prefixes(_proposal(), [2, 1])
    with pytest.raises(ValueError, match="exceeds"):
        proposal_budget_prefixes(_proposal(), [1, 5])


def test_replay_control_copies_exact_proposal_action():
    proposal = proposal_budget_prefixes(_proposal(), [2])[0]
    selection, control = replay_control_for_prefix(
        proposal, checkpoint_path="checkpoint.pth")
    assert selection["candidate_indices"] == proposal["candidate_indices"]
    assert selection["packet_size"] == 2
    assert selection["packet_count"] == 1
    assert selection["proposal_id"] == proposal["proposal_id"]
    assert control["configuration"]["proposal_id"] == proposal["proposal_id"]


def test_record_requires_real_matched_increment():
    with pytest.raises(ValueError, match="gaussian_increment"):
        validate_budget_record({**_record(128, 0.1, 10, 1),
                                "gaussian_increment": 127})


def test_pareto_and_selection_ignore_abstained_points():
    rows = [
        _record(128, 0.02, 10, 1, False),
        _record(512, 0.03, 20, 2),
        _record(1024, 0.02, 25, 3),
        _record(2048, 0.05, 40, 4),
    ]
    assert [row["budget"] for row in pareto_frontier(rows)] == [512, 2048]
    assert select_budget(rows, scene="bonsai")["selected_budget"] == 2048
    assert select_budget(
        rows, scene="bonsai", maximum_memory_cost=30)["selected_budget"] == 512
    assert select_budget(
        rows, scene="bonsai", maximum_memory_cost=1)["decision"] == "abstain"


def test_budget_outputs(tmp_path):
    rows = [_record(128, 0.01, 10, 1, False), _record(512, 0.03, 20, 2)]
    path = tmp_path / "budget_summary.csv"
    write_budget_csv(rows, path)
    with open(path, encoding="utf-8") as handle:
        assert [int(row["budget"]) for row in csv.DictReader(handle)] == [128, 512]
    table = budget_markdown(rows)
    assert "| 128 | +0.010000 dB" in table
    assert "| 512 | +0.030000 dB" in table


def _replay(branch, seed, psnr, budget=0, lpips=0.2):
    base_count = 1000
    return {
        "schema_version": "graph_cda_replay.v1",
        "scene": "bonsai", "experiment_branch": branch,
        "rollout_seed": seed, "replay_steps": 3000,
        "heldout_views": ["a", "b"],
        "gaussian_count_after_training": base_count + budget,
        "metrics_after": {"psnr": psnr, "ssim": psnr / 100},
        "extended_quality": {"mean": {
            "psnr": psnr, "ssim": psnr / 100, "lpips": lpips}},
        "resource": {"seconds": 10 + budget / 1000,
                     "peak_memory_mb": 100 + budget / 10},
    }


def test_summarize_budget_replicates_uses_worst_effect_and_noise():
    replicates = []
    for replicate_id, drift in (("r1", 0.0), ("r2", 0.01)):
        no_op = [_replay("no_op", seed, 20 + drift) for seed in (1, 2)]
        direct = [
            _replay("direct", 1, 20 + drift + 0.03, 128, 0.19),
            _replay("direct", 2, 20 + drift + 0.02, 128, 0.19),
        ]
        replicates.append({
            "replicate_id": replicate_id, "no_op": no_op, "direct": direct})
    record, evidence = summarize_budget_replicates(
        scene="bonsai", budget=128, decision_replicates=replicates)
    assert evidence["max_noise_drift_db"] == pytest.approx(0.01)
    assert evidence["worst_decision_effect_db"] == pytest.approx(0.02)
    assert record["accepted"] is True
    assert record["gaussian_increment"] == 128


def test_summarize_budget_replicates_rejects_one_bad_seed():
    replicates = []
    for replicate_id in ("r1", "r2"):
        replicates.append({
            "replicate_id": replicate_id,
            "no_op": [_replay("no_op", 1, 20), _replay("no_op", 2, 20)],
            "direct": [_replay("direct", 1, 20.03, 128),
                       _replay("direct", 2, 19.99, 128)],
        })
    record, _ = summarize_budget_replicates(
        scene="bonsai", budget=128, decision_replicates=replicates)
    assert record["accepted"] is False
