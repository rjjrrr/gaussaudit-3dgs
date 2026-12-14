import csv
import json

from gaussaudit.cli import main
from gaussaudit.schema import validate_proposal


def test_fixture_end_to_end(tmp_path):
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"tiny-fixture-checkpoint")
    provider = tmp_path / "spare.csv"
    with open(provider, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gaussian_index", "gradient_norm", "densify_weight"])
        writer.writerows([[0, 1.0, 0.5], [1, 0.8, 1.0], [2, 0.2, 2.0]])
    proposal = tmp_path / "proposal.json"
    assert main([
        "propose", "--provider", "spare", "--provider-commit", "fixture",
        "--checkpoint", str(checkpoint), "--iteration", "3000",
        "--gaussian-count", "3", "--provider-csv", str(provider),
        "--budget", "2", "--output", str(proposal),
    ]) == 0
    proposal_payload = json.loads(proposal.read_text(encoding="utf-8"))
    assert proposal_payload["candidate_indices"] == [1, 0]
    assert validate_proposal(proposal_payload)["proposal_id"] == proposal_payload["proposal_id"]

    observations = tmp_path / "observations.json"
    observations.write_text(json.dumps({"observations": [
        {"operation": operation, "outer_run": run, "psnr_gain_db": gain}
        for operation, gains in (
            ("clone", [0.1, 0.2, 0.3]),
            ("split", [-0.1, -0.2, -0.3]),
        )
        for run, gain in enumerate(gains)
    ]}), encoding="utf-8")
    certificate = tmp_path / "certificate.json"
    assert main([
        "audit", "--proposal", str(proposal),
        "--observations", str(observations),
        "--output", str(certificate),
    ]) == 0
    assert json.loads(certificate.read_text(encoding="utf-8"))["accepted_operation"] == "clone"


def test_summarize_runtime_manifest_cli(tmp_path):
    replicates = []
    for replicate_id, no_op_psnr in (("r1", 10.0), ("r2", 10.1)):
        root = tmp_path / replicate_id
        for branch, psnr in (("no_op", no_op_psnr), ("direct", no_op_psnr + 1.0)):
            target = root / branch / "seed_1"
            target.mkdir(parents=True)
            (target / "result.json").write_text(json.dumps({
                "schema_version": "graph_cda_replay.v1",
                "experiment_branch": branch,
                "rollout_seed": 1,
                "metrics_after": {"psnr": psnr},
            }), encoding="utf-8")
        replicates.append({"replicate_id": replicate_id, "root": str(root)})
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "gaussaudit.runtime_replicate_manifest.v1",
        "conditions": [{"name": "fixture", "replicates": replicates}],
    }), encoding="utf-8")
    output_json = tmp_path / "summary.json"
    output_markdown = tmp_path / "summary.md"
    assert main([
        "summarize", "--runtime-manifest", str(manifest),
        "--output-json", str(output_json),
        "--output-markdown", str(output_markdown),
    ]) == 0
    assert json.loads(output_json.read_text(encoding="utf-8"))["decision"] == "accept"


def test_audit_binds_runtime_manifest_to_action(tmp_path):
    proposal_payload = validate_proposal({
        "schema_version": "gaussaudit.proposal.v1",
        "provider": "fixture",
        "provider_commit": "abc",
        "checkpoint": {"sha256": "a" * 64, "iteration": 1,
                       "gaussian_count": 4},
        "candidate_indices": [1, 3],
        "candidate_scores": [2.0, 1.0],
        "recommended_operation": "clone",
        "seed": 7,
        "config": {},
    })
    proposal = tmp_path / "proposal.json"
    proposal.write_text(json.dumps(proposal_payload), encoding="utf-8")
    control = tmp_path / "direct_control.json"
    control.write_text(json.dumps({
        "configuration": {"proposal_id": proposal_payload["proposal_id"]},
    }), encoding="utf-8")
    replicates = []
    for replicate_id in ("r1", "r2"):
        root = tmp_path / replicate_id
        for branch, psnr in (("no_op", 10.0), ("direct", 11.0)):
            target = root / branch / "seed_1"
            target.mkdir(parents=True)
            (target / "result.json").write_text(json.dumps({
                "schema_version": "graph_cda_replay.v1",
                "experiment_branch": branch,
                "rollout_seed": 1,
                "metrics_after": {"psnr": psnr},
            }), encoding="utf-8")
        replicates.append({
            "replicate_id": replicate_id,
            "root": str(root),
            "direct_control": str(control),
        })
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "gaussaudit.runtime_replicate_manifest.v1",
        "proposal_id": proposal_payload["proposal_id"],
        "conditions": [{"name": "fixture", "replicates": replicates}],
    }), encoding="utf-8")
    certificate = tmp_path / "certificate.json"
    assert main([
        "audit", "--proposal", str(proposal),
        "--runtime-manifest", str(manifest),
        "--operation", "clone", "--output", str(certificate),
    ]) == 0
    payload = json.loads(certificate.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "gaussaudit.runtime_action_certificate.v1"
    assert payload["decision"] == "accepted"
