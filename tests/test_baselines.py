import csv

import pytest

from gaussaudit.baselines import (
    validate_matched_budget_proposals, write_baseline_csv)
from gaussaudit.providers import proposal_from_scores, random_proposal


def _gradient(budget=2):
    return proposal_from_scores(
        provider="gradient", provider_commit="abc",
        checkpoint_sha256="a" * 64, checkpoint_iteration=1,
        scores=[0.1, 0.4, 0.3], budget=budget, seed=1)


def test_baseline_proposals_are_matched():
    proposals = validate_matched_budget_proposals({
        "gradient": _gradient(),
        "random": random_proposal(
            provider_commit="abc", checkpoint_sha256="a" * 64,
            checkpoint_iteration=1, gaussian_count=3, budget=2, seed=1),
    })
    assert len(proposals["gradient"]["candidate_indices"]) == 2


def test_baseline_proposals_reject_budget_mismatch():
    with pytest.raises(ValueError, match="not checkpoint/action/budget matched"):
        validate_matched_budget_proposals({
            "small": _gradient(1), "large": _gradient(2)})


def test_baseline_csv(tmp_path):
    rows = [{
        "baseline": name, "budget": 2048, "psnr_gain": value,
        "ssim_gain": value / 10, "lpips_gain": -value / 10,
        "gaussian_count": 2048, "memory_cost": 180,
        "training_time": 2, "worst_psnr_gain": value / 2,
        "noise_threshold": 0.01, "accepted": value > 0.01,
    } for name, value in (("gradient", 0.02), ("random", 0.0))]
    path = tmp_path / "baseline_comparison.csv"
    write_baseline_csv(rows, path)
    with open(path, encoding="utf-8") as handle:
        assert [row["baseline"] for row in csv.DictReader(handle)] == [
            "gradient", "random"]
