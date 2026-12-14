"""Aggregate long-window branches without overstating statistical independence."""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any


def _metric(payload: dict[str, Any], name: str) -> float | None:
    if name in payload.get("metric_gain", {}):
        return float(payload["metric_gain"][name])
    if name in payload.get("metrics_after", {}) and name in payload.get("metrics_before", {}):
        return float(payload["metrics_after"][name]) - float(payload["metrics_before"][name])
    return None


def _final_metric(payload: dict[str, Any], name: str) -> float | None:
    if name in payload.get("extended_quality", {}).get("mean", {}):
        return float(payload["extended_quality"]["mean"][name])
    if name in payload.get("extended_quality", {}):
        return float(payload["extended_quality"][name])
    if name in payload.get("metrics_after", {}):
        return float(payload["metrics_after"][name])
    return None


def summarize_replays(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("at least one replay result is required")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        scene = row.get("scene")
        branch = row.get("experiment_branch") or row.get("branch")
        if not isinstance(scene, str) or not scene:
            raise ValueError("every replay row requires scene")
        if branch not in {"no_op", "direct", "audited"}:
            raise ValueError("branch must be no_op, direct, or audited")
        grouped[(scene, branch)].append(row)

    records = []
    for (scene, branch), group in sorted(grouped.items()):
        seeds = [row.get("outer_seed", row.get("rollout_seed")) for row in group]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"{scene}/{branch} repeats an outer seed")
        metrics = {}
        for name in ("psnr", "ssim", "lpips"):
            gains = [value for row in group if (value := _metric(row, name)) is not None]
            final = [
                value for row in group
                if (value := _final_metric(row, name)) is not None]
            metrics[name] = {
                "n_independent_outer_runs": len(final),
                "mean_final": statistics.fmean(final) if final else None,
                "worst_final": min(final) if final else None,
                "mean_within_branch_gain": (
                    statistics.fmean(gains) if gains else None),
                "worst_within_branch_gain": min(gains) if gains else None,
            }
        times = [
            float(row["resource"]["seconds"]) for row in group
            if "seconds" in row.get("resource", {})]
        memory = [
            float(row["resource"]["peak_memory_mb"]) for row in group
            if "peak_memory_mb" in row.get("resource", {})]
        gaussian_counts = [
            float(row["gaussian_count_after_training"]) for row in group
            if "gaussian_count_after_training" in row]
        records.append({
            "scene": scene,
            "branch": branch,
            "outer_run_count": len(group),
            "metrics": metrics,
            "mean_seconds": statistics.fmean(times) if times else None,
            "peak_memory_mb": max(memory) if memory else None,
            "mean_final_gaussian_count": (
                statistics.fmean(gaussian_counts) if gaussian_counts else None),
        })
    # Pair branches by the actual outer seed; never compare unpaired means.
    comparisons = []
    scenes = sorted({scene for scene, _ in grouped})
    for scene in scenes:
        by_branch = {
            branch: {
                int(row.get("outer_seed", row.get("rollout_seed"))): row
                for row in grouped.get((scene, branch), [])
            }
            for branch in ("no_op", "direct", "audited")
        }
        for left, right in (
                ("direct", "no_op"), ("audited", "no_op"),
                ("audited", "direct")):
            common = sorted(set(by_branch[left]).intersection(by_branch[right]))
            if not common:
                continue
            metric_delta = {}
            for name in ("psnr", "ssim", "lpips"):
                deltas = []
                for seed in common:
                    left_value = _final_metric(by_branch[left][seed], name)
                    right_value = _final_metric(by_branch[right][seed], name)
                    if left_value is not None and right_value is not None:
                        deltas.append(left_value - right_value)
                metric_delta[name] = {
                    "paired_outer_runs": len(deltas),
                    "mean": statistics.fmean(deltas) if deltas else None,
                    "worst": min(deltas) if deltas else None,
                    "values": deltas,
                }
            count_deltas = [
                float(by_branch[left][seed]["gaussian_count_after_training"])
                - float(by_branch[right][seed]["gaussian_count_after_training"])
                for seed in common]
            time_deltas = [
                float(by_branch[left][seed]["resource"]["seconds"])
                - float(by_branch[right][seed]["resource"]["seconds"])
                for seed in common]
            memory_deltas = [
                float(by_branch[left][seed]["resource"]["peak_memory_mb"])
                - float(by_branch[right][seed]["resource"]["peak_memory_mb"])
                for seed in common]
            comparisons.append({
                "scene": scene,
                "comparison": f"{left}_minus_{right}",
                "outer_seeds": common,
                "metric_delta": metric_delta,
                "mean_gaussian_count_delta": statistics.fmean(count_deltas),
                "mean_seconds_delta": statistics.fmean(time_deltas),
                "mean_peak_memory_mb_delta": statistics.fmean(memory_deltas),
            })
    return {
        "schema_version": "gaussaudit.summary.v1",
        "independence_unit": "process-isolated outer seed",
        "records": records,
        "paired_comparisons": comparisons,
    }


def markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# GaussAudit Long-Horizon Summary",
        "",
        "Independent unit: process-isolated outer seed. Inner repeats are not "
        "counted as independent samples.",
        "",
        "| Scene | Branch | Outer runs | PSNR final mean/worst | SSIM final mean | "
        "LPIPS final mean | Final Gaussians | Time (s) | Peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["records"]:
        metric = row["metrics"]
        psnr = metric["psnr"]
        def display(value: Any, digits: int = 5) -> str:
            return "NA" if value is None else f"{float(value):.{digits}f}"
        lines.append(
            f"| {row['scene']} | {row['branch']} | {row['outer_run_count']} | "
            f"{display(psnr['mean_final'])}/{display(psnr['worst_final'])} | "
            f"{display(metric['ssim']['mean_final'])} | "
            f"{display(metric['lpips']['mean_final'])} | "
            f"{display(row['mean_final_gaussian_count'], 0)} | "
            f"{display(row['mean_seconds'], 1)} | "
            f"{display(row['peak_memory_mb'], 1)} |")
    lines.append("")
    lines.extend([
        "## Paired branch effects",
        "",
        "| Scene | Comparison | Runs | Delta PSNR mean/worst | Delta SSIM mean | "
        "Delta LPIPS mean | Delta Gaussians | Delta Time (s) | Delta Peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary.get("paired_comparisons", []):
        metric = row["metric_delta"]
        lines.append(
            f"| {row['scene']} | {row['comparison']} | "
            f"{metric['psnr']['paired_outer_runs']} | "
            f"{display(metric['psnr']['mean'])}/{display(metric['psnr']['worst'])} | "
            f"{display(metric['ssim']['mean'])} | "
            f"{display(metric['lpips']['mean'])} | "
            f"{display(row['mean_gaussian_count_delta'], 0)} | "
            f"{display(row['mean_seconds_delta'], 3)} | "
            f"{display(row['mean_peak_memory_mb_delta'], 1)} |")
    lines.append("")
    return "\n".join(lines)
