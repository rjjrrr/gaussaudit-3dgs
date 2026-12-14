"""Paired analysis for one-trajectory multi-horizon replay results."""

from __future__ import annotations

from statistics import mean


def _seed_map(results, branch):
    mapped = {}
    for payload in results:
        if payload.get("schema_version") != "graph_cda_replay.v1":
            raise ValueError("unsupported replay result")
        if payload.get("experiment_branch") != branch:
            raise ValueError(f"expected {branch} replay branch")
        seed = int(payload["rollout_seed"])
        if seed in mapped:
            raise ValueError(f"duplicate outer seed: {seed}")
        mapped[seed] = payload
    return mapped


def _timeline(payload):
    timeline = {}
    for item in payload.get("horizon_metrics", []):
        step = int(item["step"])
        if step in timeline:
            raise ValueError(f"duplicate horizon step: {step}")
        timeline[step] = item
    if not timeline or 0 not in timeline:
        raise ValueError("horizon timeline must include step zero")
    return timeline


def _optional_delta(direct, baseline, path):
    try:
        left = direct
        right = baseline
        for key in path:
            left = left[key]
            right = right[key]
        return float(left) - float(right)
    except (KeyError, TypeError, ValueError):
        return None


def _stable_throughput(payload, maximum_ratio=1.20):
    """Reject timing runs that did not reach a stable GPU clock regime."""
    try:
        values = [float(value) for value in payload["throughput"]["fps_per_repeat"]]
    except (KeyError, TypeError, ValueError):
        return False
    return (len(values) >= 3 and min(values) > 0
            and max(values) / min(values) <= maximum_ratio)


def summarize_horizon_pairs(no_op_results, direct_results, margin_db=0.0):
    """Summarize matched direct-minus-no-op effects by outer seed.

    Statistical units are process-isolated outer seeds.  Horizon observations
    from one seed are treated as a trajectory, never as independent samples.
    """
    no_op = _seed_map(no_op_results, "no_op")
    direct = _seed_map(direct_results, "direct")
    if set(no_op) != set(direct):
        raise ValueError("no-op and direct outer seed sets differ")
    seeds = sorted(no_op)
    if not seeds:
        raise ValueError("no paired outer seeds")

    no_op_timeline = {seed: _timeline(no_op[seed]) for seed in seeds}
    direct_timeline = {seed: _timeline(direct[seed]) for seed in seeds}
    steps = sorted(no_op_timeline[seeds[0]])
    for seed in seeds:
        if sorted(no_op_timeline[seed]) != steps:
            raise ValueError("no-op horizon coverage differs across seeds")
        if sorted(direct_timeline[seed]) != steps:
            raise ValueError("direct and no-op horizon coverage differ")
    final_step = steps[-1]

    per_seed = {}
    for seed in seeds:
        deltas = {}
        for step in steps:
            d_metrics = direct_timeline[seed][step]["metrics"]
            n_metrics = no_op_timeline[seed][step]["metrics"]
            deltas[str(step)] = {
                "psnr_db": float(d_metrics["psnr"]) - float(n_metrics["psnr"]),
                "ssim": float(d_metrics["ssim"]) - float(n_metrics["ssim"]),
                "l1": float(d_metrics["l1"]) - float(n_metrics["l1"]),
            }
        per_seed[str(seed)] = deltas

    horizons = []
    final_signs = {
        seed: per_seed[str(seed)][str(final_step)]["psnr_db"] > margin_db
        for seed in seeds
    }
    for step in steps:
        values = [
            per_seed[str(seed)][str(step)]["psnr_db"] for seed in seeds]
        accepted = all(value > margin_db for value in values)
        agreement = sum(
            (value > margin_db) == final_signs[seed]
            for seed, value in zip(seeds, values))
        horizons.append({
            "step": step,
            "mean_psnr_delta_db": mean(values),
            "worst_psnr_delta_db": min(values),
            "best_psnr_delta_db": max(values),
            "positive_seed_count": sum(value > margin_db for value in values),
            "outer_seed_count": len(seeds),
            "sign_agreement_with_final_count": agreement,
            "sign_agreement_with_final_rate": agreement / len(seeds),
            "all_seed_gate_accepts": accepted,
            "gate_matches_final": accepted == all(final_signs.values()),
        })

    stable_fps_pairs = [
        _stable_throughput(direct[seed]) and _stable_throughput(no_op[seed])
        for seed in seeds]
    resource_deltas = {
        "gaussian_count": [
            int(direct[seed]["gaussian_count_after_training"])
            - int(no_op[seed]["gaussian_count_after_training"])
            for seed in seeds],
        "training_seconds": [
            float(direct[seed]["resource"]["seconds"])
            - float(no_op[seed]["resource"]["seconds"])
            for seed in seeds],
        "peak_memory_mb": [
            float(direct[seed]["resource"]["peak_memory_mb"])
            - float(no_op[seed]["resource"]["peak_memory_mb"])
            for seed in seeds],
        "lpips": [
            _optional_delta(
                direct[seed], no_op[seed],
                ("extended_quality", "mean", "lpips"))
            for seed in seeds],
        "fps_median": [
            _optional_delta(
                direct[seed], no_op[seed],
                ("throughput", "fps_median"))
            for seed in seeds],
    }
    resource_mean = {
        key: (mean(
            value for index, value in enumerate(values)
            if value is not None
            and (key != "fps_median" or stable_fps_pairs[index]))
              if any(
                  value is not None
                  and (key != "fps_median" or stable_fps_pairs[index])
                  for index, value in enumerate(values)) else None)
        for key, values in resource_deltas.items()
    }
    return {
        "schema_version": "gaussaudit.horizon_curve_summary.v1",
        "statistical_unit": "process-isolated outer seed",
        "outer_seeds": seeds,
        "final_step": final_step,
        "margin_db": float(margin_db),
        "per_seed": per_seed,
        "horizons": horizons,
        "resource_deltas_per_seed": resource_deltas,
        "resource_delta_mean": resource_mean,
        "throughput_stable_pairs": stable_fps_pairs,
        "throughput_stable_pair_count": sum(stable_fps_pairs),
    }
