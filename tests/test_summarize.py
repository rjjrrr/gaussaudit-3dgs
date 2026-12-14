import pytest

from gaussaudit.summarize import markdown, summarize_replays


def row(scene, branch, seed, gain):
    return {
        "scene": scene,
        "branch": branch,
        "outer_seed": seed,
        "metric_gain": {"psnr": gain, "ssim": gain / 10, "lpips": -gain / 10},
        "metrics_after": {"psnr": gain, "ssim": gain / 10, "lpips": -gain / 10},
        "gaussian_count_after_training": 100,
        "resource": {"seconds": 2.0, "peak_memory_mb": 50.0},
    }


def test_summary_counts_outer_runs():
    result = summarize_replays([
        row("chair", "audited", 1, 0.1),
        row("chair", "audited", 2, 0.2),
    ])
    assert result["records"][0]["outer_run_count"] == 2
    assert result["records"][0]["metrics"]["psnr"]["mean_within_branch_gain"] == pytest.approx(0.15)


def test_duplicate_outer_seed_rejected():
    with pytest.raises(ValueError, match="seed"):
        summarize_replays([
            row("chair", "audited", 1, 0.1),
            row("chair", "audited", 1, 0.2),
        ])


def test_markdown_contains_cost_columns():
    text = markdown(summarize_replays([row("ship", "direct", 1, 0.1)]))
    assert "Peak MiB" in text
    assert "Final Gaussians" in text


def test_paired_comparison_uses_matching_seed():
    result = summarize_replays([
        row("chair", "no_op", 1, 0.1),
        row("chair", "direct", 1, 0.3),
    ])
    comparison = result["paired_comparisons"][0]
    assert comparison["comparison"] == "direct_minus_no_op"
    # ``row`` uses gain as its final value in the test fixture.
    assert comparison["metric_delta"]["psnr"]["mean"] == pytest.approx(0.2)
