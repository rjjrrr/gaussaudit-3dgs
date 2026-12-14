import pytest

from gaussaudit.providers import (
    external_ranked_proposal,
    proposal_from_scores,
    random_proposal,
    spare_runtime_proposal,
)


COMMON = {
    "provider_commit": "commit",
    "checkpoint_sha256": "1" * 64,
    "checkpoint_iteration": 3000,
    "budget": 2,
    "seed": 3407,
}


def test_score_provider_is_deterministic_on_ties():
    result = proposal_from_scores(
        provider="gradient", scores=[1.0, 2.0, 2.0], **COMMON)
    assert result["candidate_indices"] == [1, 2]


def test_spare_uses_official_weighted_gradient_semantics():
    result = spare_runtime_proposal(
        densify_weight=[2.0, 0.5, 1.0],
        gradient_norm=[0.4, 1.0, 0.7],
        **COMMON,
    )
    assert result["candidate_indices"] == [0, 2]
    assert result["provider"] == "SPARE-GS.online_budget_manager"


def test_spare_length_mismatch_rejected():
    with pytest.raises(ValueError, match="lengths"):
        spare_runtime_proposal(
            densify_weight=[1.0], gradient_norm=[1.0, 2.0], **COMMON)


def test_random_provider_reproducible():
    args = dict(COMMON)
    args["gaussian_count"] = 10
    assert random_proposal(**args)["candidate_indices"] == random_proposal(**args)["candidate_indices"]


def test_budget_larger_than_population_rejected():
    args = dict(COMMON)
    args["budget"] = 4
    with pytest.raises(ValueError, match="budget"):
        proposal_from_scores(provider="gradient", scores=[1.0, 2.0], **args)


def test_external_provider_preserves_exact_prefix():
    args = dict(COMMON)
    result = external_ranked_proposal(
        payload={"schema_version": "old.v1", "candidate_indices": [4, 2, 3]},
        provider="legacy-budgeted", gaussian_count=5, **args)
    assert result["candidate_indices"] == [4, 2]
    assert result["config"]["proposal_preserving"] is True
