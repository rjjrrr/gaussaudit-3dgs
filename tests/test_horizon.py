from gaussaudit.horizon import summarize_horizon_pairs
import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "summarize_horizon_curve.py"
SPEC = importlib.util.spec_from_file_location("summarize_horizon_curve", SCRIPT_PATH)
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def replay(branch, seed, values):
    return {
        "schema_version": "graph_cda_replay.v1",
        "experiment_branch": branch,
        "rollout_seed": seed,
        "horizon_metrics": [
            {"step": step, "metrics": {"psnr": psnr, "ssim": psnr / 10,
                                         "l1": 1 - psnr / 10}}
            for step, psnr in values],
        "gaussian_count_after_training": 10 + (branch == "direct"),
        "resource": {"seconds": 2 + (branch == "direct"),
                     "peak_memory_mb": 3 + (branch == "direct")},
        "extended_quality": {"mean": {
            "lpips": 0.2 + 0.01 * (branch == "direct")}},
        "throughput": {
            "fps_median": 100 - 2 * (branch == "direct"),
            "fps_per_repeat": ([98, 100, 99] if branch == "direct"
                               else [99, 101, 100])},
    }


def test_summarizes_paired_sign_reversal_without_inflating_sample_count():
    no_op = [replay("no_op", 1, [(0, 1), (5, 2), (10, 3)]),
             replay("no_op", 2, [(0, 1), (5, 2), (10, 3)])]
    direct = [replay("direct", 1, [(0, 1), (5, 2.1), (10, 2.9)]),
              replay("direct", 2, [(0, 1), (5, 1.9), (10, 3.1)])]
    result = summarize_horizon_pairs(no_op, direct)
    assert result["outer_seeds"] == [1, 2]
    assert result["horizons"][1]["sign_agreement_with_final_count"] == 0
    assert result["resource_delta_mean"]["gaussian_count"] == 1
    assert abs(result["resource_delta_mean"]["lpips"] - 0.01) < 1e-12
    assert result["throughput_stable_pair_count"] == 2


def test_rejects_mismatched_seed_sets():
    try:
        summarize_horizon_pairs(
            [replay("no_op", 1, [(0, 1), (1, 2)])],
            [replay("direct", 2, [(0, 1), (1, 2)])])
    except ValueError as error:
        assert "seed sets" in str(error)
    else:
        raise AssertionError("mismatched seeds were accepted")


def test_markdown_handles_uncollected_optional_metrics():
    no_op = [replay("no_op", 1, [(0, 1), (1, 2)])]
    direct = [replay("direct", 1, [(0, 1), (1, 2.1)])]
    del no_op[0]["extended_quality"]
    del direct[0]["extended_quality"]
    summary = summarize_horizon_pairs(no_op, direct)
    assert "LPIPS: not collected" in SCRIPT.markdown(summary)
