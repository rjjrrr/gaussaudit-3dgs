import copy

import pytest

from gaussaudit.schema import validate_proposal


@pytest.fixture
def proposal():
    return {
        "schema_version": "gaussaudit.proposal.v1",
        "provider": "SPARE-GS.online_budget_manager",
        "provider_commit": "abc123",
        "checkpoint": {
            "sha256": "a" * 64,
            "iteration": 3000,
            "gaussian_count": 4,
        },
        "candidate_indices": [2, 0],
        "candidate_scores": [0.8, 0.7],
        "recommended_operation": "clone",
        "seed": 3407,
        "config": {},
    }


def test_valid_proposal_gets_stable_id(proposal):
    first = validate_proposal(proposal)
    second = validate_proposal(copy.deepcopy(proposal))
    assert first["proposal_id"] == second["proposal_id"]


def test_stale_iteration_rejected(proposal):
    with pytest.raises(ValueError, match="stale"):
        validate_proposal(proposal, expected_iteration=7000)


def test_checkpoint_hash_mismatch_rejected(proposal):
    with pytest.raises(ValueError, match="SHA256"):
        validate_proposal(proposal, expected_checkpoint_sha256="b" * 64)


def test_gaussian_count_mismatch_rejected(proposal):
    with pytest.raises(ValueError, match="Gaussian count"):
        validate_proposal(proposal, expected_gaussian_count=5)


def test_misaligned_scores_rejected(proposal):
    proposal["candidate_scores"] = [1.0]
    with pytest.raises(ValueError, match="align"):
        validate_proposal(proposal)


def test_invalid_digest_rejected(proposal):
    proposal["checkpoint"]["sha256"] = "not-a-hash"
    with pytest.raises(ValueError, match="digest"):
        validate_proposal(proposal)

