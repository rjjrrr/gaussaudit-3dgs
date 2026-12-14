"""Process-isolated fixed-topology Graphdeco continuation for GaussAudit.

This intentionally small integration replaces the historical experiment tree.
It loads a Graphdeco checkpoint, optionally applies the exact frozen parent
set, continues optimization with ADC disabled, and writes one auditable JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch


def parse_steps(values, replay_steps):
    steps = sorted({int(value) for value in values if 0 < int(value) <= replay_steps})
    return steps or [replay_steps]


def evaluate(cameras, model, pipe, background, train_test_exp):
    from gaussian_renderer import render
    from utils.image_utils import psnr
    from utils.loss_utils import l1_loss, ssim

    rows = []
    with torch.no_grad():
        for camera in cameras:
            image = render(camera, model, pipe, background,
                           separate_sh=True,
                           use_trained_exp=train_test_exp)["render"]
            target = camera.original_image.cuda()
            rows.append((float(l1_loss(image, target)),
                         float(psnr(image, target).mean()),
                         float(ssim(image, target))))
    return {"l1": sum(row[0] for row in rows) / len(rows),
            "psnr": sum(row[1] for row in rows) / len(rows),
            "ssim": sum(row[2] for row in rows) / len(rows)}


def evaluate_extended(cameras, model, pipe, background, train_test_exp):
    """Compute the paper metrics with one persistent LPIPS network."""
    from gaussian_renderer import render
    from lpipsPyTorch.modules.lpips import LPIPS
    from utils.image_utils import psnr
    from utils.loss_utils import l1_loss, ssim

    criterion = LPIPS("alex", "0.1").cuda().eval()
    rows = []
    with torch.no_grad():
        for camera in cameras:
            image = render(camera, model, pipe, background,
                           separate_sh=True,
                           use_trained_exp=train_test_exp)["render"]
            target = camera.original_image.cuda()
            rows.append({
                "image_name": camera.image_name,
                "psnr": float(psnr(image, target).mean()),
                "ssim": float(ssim(image, target)),
                "l1": float(l1_loss(image, target)),
                "lpips": float(criterion(image[None], target[None]).mean()),
            })
    keys = ("psnr", "ssim", "l1", "lpips")
    return {
        "view_count": len(rows),
        "lpips_backbone": "alex",
        "mean": {key: statistics.fmean(row[key] for row in rows) for key in keys},
        "per_view": rows,
    }


def measure_throughput(cameras, model, pipe, background, train_test_exp,
                       *, warmup_frames=5, repeats=5):
    """Measure held-out rendering throughput with CUDA synchronization."""
    from gaussian_renderer import render

    with torch.no_grad():
        for camera in cameras[:warmup_frames]:
            render(camera, model, pipe, background, separate_sh=True,
                   use_trained_exp=train_test_exp)
        torch.cuda.synchronize()
        seconds = []
        for _ in range(repeats):
            started = time.perf_counter()
            for camera in cameras:
                render(camera, model, pipe, background, separate_sh=True,
                       use_trained_exp=train_test_exp)
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - started)
    fps = [len(cameras) / value for value in seconds]
    median = statistics.median(fps)
    return {
        "warmup_frames": min(warmup_frames, len(cameras)),
        "repeats": repeats,
        "seconds_per_repeat": seconds,
        "fps_per_repeat": fps,
        "fps_mean": statistics.fmean(fps),
        "fps_median": median,
        "milliseconds_per_frame_median": 1000.0 / median,
    }


def optimize(cameras, model, pipe, background, opt, start_iteration,
             train_test_exp):
    from gaussian_renderer import render
    from utils.loss_utils import l1_loss, ssim

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    sparse = opt.optimizer_type == "sparse_adam"
    for offset, camera in enumerate(cameras, start=1):
        model.update_learning_rate(start_iteration + offset)
        package = render(camera, model, pipe, background,
                         separate_sh=True, use_trained_exp=train_test_exp)
        target = camera.original_image.cuda()
        loss_l1 = l1_loss(package["render"], target)
        loss = ((1.0 - opt.lambda_dssim) * loss_l1
                + opt.lambda_dssim * (1.0 - ssim(package["render"], target)))
        loss.backward()
        if sparse:
            model.optimizer.step(package["radii"] > 0, package["radii"].shape[0])
        else:
            model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {"seconds": time.perf_counter() - started,
            "peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 ** 2)}


def action_indices(summary, branch, packet_count):
    if branch == "baseline":
        return {"clone": [], "split": []}
    local_path = Path(summary["_path"]).with_name("local_packets.json")
    packets = json.loads(local_path.read_text(encoding="utf-8"))
    count = packet_count if packet_count >= 0 else int(summary.get("accepted_packet_count", 0))
    if isinstance(packets, list):
        selected = packets[:count]
    elif "candidate_indices" in packets:
        packet_size = int(packets.get("packet_size", len(packets["candidate_indices"])))
        selected = [{"candidate_indices": packets["candidate_indices"][:count * packet_size]}]
    else:
        selected = packets.get("packets", [])[:count]
    indices = []
    for packet in selected:
        values = packet.get("parent_indices", packet.get("indices", packet.get("candidate_indices", [])))
        indices.extend(int(value) for value in values)
    operation = "split" if branch.endswith("split") else "clone"
    return {"clone": indices if operation == "clone" else [],
            "split": indices if operation == "split" else []}


def main(argv=None):
    graphdeco = os.environ.get("GAUSSAUDIT_GRAPHDECO_ROOT")
    if graphdeco and graphdeco not in sys.path:
        sys.path.insert(0, graphdeco)
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from scene import GaussianModel, Scene
    from scene.gaussian_shadow import shadow_clone, shadow_split
    from utils.general_utils import safe_state

    parser = argparse.ArgumentParser()
    model_args, opt_args, pipe_args = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--start_checkpoint", required=True)
    parser.add_argument("--audit_summary", required=True)
    parser.add_argument("--branch", choices=("baseline", "accepted", "top_gradient_clone", "top_gradient_split"), required=True)
    parser.add_argument("--direct_packet_count", type=int, default=-1)
    parser.add_argument("--replay_steps", type=int, required=True)
    parser.add_argument("--heldout_views", type=int, default=0)
    parser.add_argument("--rollout_seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--result_scene", required=True)
    parser.add_argument("--result_branch", required=True)
    parser.add_argument("--evaluation_milestones", nargs="*", type=int, default=[])
    parser.add_argument("--optimization_boundaries", nargs="*", type=int, default=[])
    parser.add_argument("--extended_metrics", action="store_true")
    parser.add_argument("--torch_home", default="")
    args = parser.parse_args(argv)
    if args.torch_home:
        os.environ["TORCH_HOME"] = str(Path(args.torch_home).resolve())
    safe_state(True)
    dataset, opt, pipe = model_args.extract(args), opt_args.extract(args), pipe_args.extract(args)
    Path(dataset.model_path).mkdir(parents=True, exist_ok=True)
    model = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, model, shuffle=False)
    payload = torch.load(args.start_checkpoint, weights_only=False)
    capture, iteration = payload[0], int(payload[1])
    exposure = model._exposure
    exposure_mapping = dict(model.exposure_mapping)
    model.restore(capture, opt)
    # Graphdeco checkpoints omit exposure tensors. Preserve the identity
    # exposures and image mapping created while Scene loads the cameras.
    model._exposure = exposure
    model.exposure_mapping = exposure_mapping
    model.pretrained_exposures = None
    summary = json.loads(Path(args.audit_summary).read_text(encoding="utf-8"))
    summary["_path"] = str(Path(args.audit_summary).resolve())
    groups = action_indices(summary, args.branch, args.direct_packet_count)
    heldout = scene.getTestCameras() or scene.getTrainCameras()
    if args.heldout_views > 0:
        heldout = heldout[:args.heldout_views]
    train = scene.getTrainCameras()
    generator = torch.Generator(device="cpu").manual_seed(args.rollout_seed)
    order = torch.randperm(len(train), generator=generator).tolist()
    rollout = [train[order[index % len(order)]] for index in range(args.replay_steps)]
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    before = evaluate(heldout, model, pipe, background, dataset.train_test_exp)
    count_before = int(model.get_xyz.shape[0])
    if groups["clone"]:
        shadow_clone(model, groups["clone"])
    if groups["split"]:
        shadow_split(model, groups["split"])
    count_after = int(model.get_xyz.shape[0])
    milestones = parse_steps(args.evaluation_milestones or args.optimization_boundaries, args.replay_steps)
    horizon = [{"step": 0, "metrics": before, "gaussian_count": count_after,
                "training_seconds": 0.0, "peak_memory_mb": 0.0}]
    elapsed, peak, previous = 0.0, 0.0, 0
    for milestone in milestones:
        resource = optimize(rollout[previous:milestone], model, pipe, background,
                            opt, iteration + previous, dataset.train_test_exp)
        elapsed += resource["seconds"]
        peak = max(peak, resource["peak_memory_mb"])
        metrics = evaluate(heldout, model, pipe, background, dataset.train_test_exp)
        horizon.append({"step": milestone, "metrics": metrics,
                        "gaussian_count": int(model.get_xyz.shape[0]),
                        "training_seconds": elapsed, "peak_memory_mb": peak})
        previous = milestone
    after = horizon[-1]["metrics"]
    result = {"schema_version": "graph_cda_replay.v1", "branch": args.branch,
              "scene": args.result_scene, "experiment_branch": args.result_branch,
              "checkpoint_iteration": iteration, "rollout_seed": args.rollout_seed,
              "replay_steps": args.replay_steps,
              "heldout_views": [camera.image_name for camera in heldout],
              "accepted_packet_count": int(summary.get("accepted_packet_count", 0)),
              "applied_parent_count": {key: len(value) for key, value in groups.items()},
              "gaussian_count_before": count_before,
              "gaussian_count_after_action": count_after,
              "gaussian_count_after_training": int(model.get_xyz.shape[0]),
              "metrics_before": before, "metrics_after": after,
              "metric_gain": {key: after[key] - before[key] for key in before},
              "horizon_metrics": horizon,
              "resource": {"seconds": elapsed, "peak_memory_mb": peak}}
    if args.extended_metrics:
        result["extended_quality"] = evaluate_extended(
            heldout, model, pipe, background, dataset.train_test_exp)
        result["throughput"] = measure_throughput(
            heldout, model, pipe, background, dataset.train_test_exp)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
