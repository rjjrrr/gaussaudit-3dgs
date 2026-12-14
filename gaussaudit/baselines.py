"""Matched-budget validation and tabulation for lightweight baselines."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .schema import validate_proposal


BASELINE_FIELDS = (
    "baseline", "budget", "psnr_gain", "ssim_gain", "lpips_gain",
    "gaussian_count", "memory_cost", "training_time", "worst_psnr_gain",
    "noise_threshold", "accepted",
)


def validate_matched_budget_proposals(
    proposals: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if len(proposals) < 2:
        raise ValueError("at least two baseline proposals are required")
    normalized = {
        name: validate_proposal(payload) for name, payload in proposals.items()}
    first = next(iter(normalized.values()))
    expected = (
        first["checkpoint"], first["recommended_operation"],
        len(first["candidate_indices"]))
    for name, proposal in normalized.items():
        observed = (
            proposal["checkpoint"], proposal["recommended_operation"],
            len(proposal["candidate_indices"]))
        if observed != expected:
            raise ValueError(f"baseline {name} is not checkpoint/action/budget matched")
    return normalized


def write_baseline_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    if not rows:
        raise ValueError("at least one baseline row is required")
    budgets = {int(row["budget"]) for row in rows}
    if len(budgets) != 1:
        raise ValueError("baseline rows must use one matched budget")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BASELINE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in BASELINE_FIELDS})
