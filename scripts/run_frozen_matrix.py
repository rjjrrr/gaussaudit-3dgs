"""Resumable process-isolated long-horizon replay matrix.

The script intentionally launches one Python process per scene/branch/seed.
This avoids reusing a CUDA context after topology replacement and makes the
outer seed—not an inner rollout—the independent experimental unit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


BRANCH_ARGUMENTS = {
    "no_op": ["--branch", "baseline"],
    "direct": [
        "--branch", "top_gradient_clone", "--direct_packet_count", "1"],
    "audited": ["--branch", "accepted"],
}


def expand_path(value: str) -> str:
    """Resolve portable manifest paths and fail on missing environment vars."""
    expanded = os.path.expandvars(value)
    if "$" in expanded or "%" in expanded:
        raise ValueError(f"unresolved environment variable in path: {value}")
    return str(Path(expanded).expanduser().resolve())


def load_manifest(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != "gaussaudit.replay_manifest.v1":
        raise ValueError("unsupported replay manifest")
    return payload


def valid_result(path: Path, scene: str, branch: str, seed: int,
                 milestones=None) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        identity_matches = (
            payload.get("schema_version") == "graph_cda_replay.v1"
            and payload.get("scene") == scene
            and payload.get("experiment_branch") == branch
            and int(payload.get("rollout_seed")) == seed)
        if not identity_matches:
            return False
        if milestones:
            observed = [
                int(item["step"])
                for item in payload.get("horizon_metrics", [])]
            expected = [0] + sorted({int(value) for value in milestones})
            return observed == expected
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--graphdeco-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--extended-metrics", action="store_true")
    parser.add_argument(
        "--torch-home", default="",
        help="Shared pretrained-weight cache; defaults under output-root.")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    graphdeco = Path(args.graphdeco_root).resolve()
    runner = Path(__file__).resolve().parents[1] / "integrations" / "graphdeco" / "replay_worker.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    completed = []
    branches = manifest.get("branches", ["no_op", "direct", "audited"])
    unknown = sorted(set(branches) - set(BRANCH_ARGUMENTS))
    if unknown:
        raise ValueError(f"unsupported replay branches: {unknown}")
    milestones = manifest.get("evaluation_milestones", [])
    optimization_boundaries = manifest.get("optimization_boundaries", [])
    if milestones and optimization_boundaries:
        raise ValueError(
            "evaluation_milestones and optimization_boundaries are exclusive")

    for scene in manifest["scenes"]:
        scene_name = scene["name"]
        for branch in branches:
            for seed in manifest["outer_seeds"]:
                target_dir = output_root / scene_name / branch / f"seed_{seed}"
                result_path = target_dir / "result.json"
                if valid_result(
                        result_path, scene_name, branch, int(seed), milestones):
                    completed.append(str(result_path))
                    continue
                target_dir.mkdir(parents=True, exist_ok=True)
                command = [
                    args.python, str(runner),
                    "-s", expand_path(scene["source"]),
                    "-m", str(target_dir / "model"),
                    "--eval",
                    "-r", str(scene.get("resolution", 4)),
                    "--start_checkpoint", expand_path(scene["checkpoint"]),
                    "--audit_summary", expand_path(scene["audit_summary"]),
                    "--replay_steps", str(manifest["replay_steps"]),
                    "--heldout_views", str(manifest["heldout_views"]),
                    "--rollout_seed", str(seed),
                    "--output", str(result_path),
                    "--result_scene", scene_name,
                    "--result_branch", branch,
                    *BRANCH_ARGUMENTS[branch],
                ]
                if milestones:
                    command.extend([
                        "--evaluation_milestones",
                        *[str(value) for value in milestones]])
                if optimization_boundaries:
                    command.extend([
                        "--optimization_boundaries",
                        *[str(value) for value in optimization_boundaries]])
                if scene.get("white_background", False):
                    command.append("-w")
                if args.extended_metrics:
                    torch_home = (
                        Path(args.torch_home).resolve() if args.torch_home
                        else output_root / ".torch_cache")
                    command.extend([
                        "--extended_metrics",
                        "--torch_home", str(torch_home)])
                environment = dict(os.environ)
                environment["GAUSSAUDIT_GRAPHDECO_ROOT"] = str(graphdeco)
                environment["PYTHONPATH"] = os.pathsep.join(filter(None, [
                    str(graphdeco), environment.get("PYTHONPATH", "")]))
                log_path = target_dir / "worker.log"
                with open(log_path, "w", encoding="utf-8") as log:
                    completed_process = subprocess.run(
                        command,
                        cwd=str(graphdeco),
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if completed_process.returncode != 0:
                    raise RuntimeError(
                        f"{scene_name}/{branch}/{seed} failed; see {log_path}")
                if not valid_result(
                        result_path, scene_name, branch, int(seed), milestones):
                    raise RuntimeError(f"worker produced invalid result: {result_path}")
                completed.append(str(result_path))
                print(f"completed {scene_name}/{branch}/{seed}", flush=True)

    receipt = {
        "schema_version": "gaussaudit.replay_matrix_receipt.v1",
        "manifest": str(Path(args.manifest).resolve()),
        "completed_result_count": len(completed),
        "results": completed,
    }
    (output_root / "matrix_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
