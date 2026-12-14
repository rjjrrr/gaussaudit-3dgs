import copy

import pytest

from gaussaudit.certificate import build_certificate, validate_certificate
from gaussaudit.schema import validate_proposal


def proposal():
    return validate_proposal({
        "schema_version": "gaussaudit.proposal.v1",
        "provider": "gradient",
        "provider_commit": "commit",
        "checkpoint": {
            "sha256": "2" * 64,
            "iteration": 3000,
            "gaussian_count": 8,
        },
        "candidate_indices": [0, 1],
        "candidate_scores": [2.0, 1.0],
        "recommended_operation": "clone",
        "seed": 3407,
        "config": {},
    })


def observations(clone=(0.1, 0.2, 0.3), split=(-0.1, -0.2, -0.3)):
    rows = []
    for operation, values in (("clone", clone), ("split", split)):
        rows.extend({
            "operation": operation,
            "outer_run": run,
            "psnr_gain_db": value,
        } for run, value in enumerate(values))
    return rows


def test_clone_accepted_when_all_outer_runs_clear_margin():
    cert = build_certificate(proposal(), observations())
    assert cert["decision"] == "accepted"
    assert cert["accepted_operation"] == "clone"


def test_abstains_on_one_negative_outer_run():
    cert = build_certificate(
        proposal(), observations(clone=(0.1, -0.01, 0.3)))
    assert cert["decision"] == "abstain"


def test_abstains_when_coverage_is_incomplete():
    cert = build_certificate(
        proposal(), observations(clone=(0.1, 0.2), split=(-0.1, -0.2)),
        required_outer_runs=3)
    assert cert["decision"] == "abstain"


def test_higher_safe_mean_selects_split():
    cert = build_certificate(
        proposal(), observations(clone=(0.1, 0.1, 0.1), split=(0.2, 0.2, 0.2)))
    assert cert["accepted_operation"] == "split"


def test_duplicate_outer_run_rejected():
    rows = observations()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        build_certificate(proposal(), rows)


def test_tampered_certificate_rejected():
    cert = build_certificate(proposal(), observations())
    cert["candidate_indices"] = [3]
    with pytest.raises(ValueError, match="hash"):
        validate_certificate(cert, checkpoint_sha256="2" * 64)


def test_wrong_checkpoint_rejected():
    cert = build_certificate(proposal(), observations())
    with pytest.raises(ValueError, match="checkpoint"):
        validate_certificate(cert, checkpoint_sha256="3" * 64)

