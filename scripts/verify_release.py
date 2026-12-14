"""Verify that the compact v0.5 release is complete and content-identical."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gaussaudit.schema import validate_proposal


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--artifact-root", help="Optionally verify the two large checkpoints.")
    parser.add_argument("--graphdeco-root", help="Optionally verify the retained GPU runtime files.")
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    failures = []

    manifest = root / "results" / "v0_5" / "EVIDENCE_SHA256.txt"
    entries = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        path = root / relative
        entries.append(path)
        if not path.is_file() or sha256(path) != expected:
            failures.append(f"evidence hash mismatch: {relative}")
    if len(entries) != 124:
        failures.append(f"expected 124 evidence files, found {len(entries)}")

    raw = list((root / "results" / "v0_5").glob("*/raw/**/*.json"))
    if len(raw) != 108:
        failures.append(f"expected 108 raw GPU JSON files, found {len(raw)}")
    with (root / "results" / "v0_5" / "final_results.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 7:
        failures.append(f"expected 7 final result rows, found {len(rows)}")

    figure_root = root / "results" / "v0_5" / "figures"
    png = {path.stem for path in figure_root.glob("*.png")}
    pdf = {path.stem for path in figure_root.glob("*.pdf")}
    if len(png) != 6 or png != pdf:
        failures.append("expected the same six figures in PNG and PDF")

    proposal_count = 0
    for path in (root / "configs" / "v0_5").rglob("proposal.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        observed = validate_proposal(payload)["proposal_id"]
        proposal_count += 1
        if observed != payload.get("proposal_id"):
            failures.append(f"proposal identity mismatch: {path.relative_to(root)}")
    if proposal_count != 6:
        failures.append(f"expected 6 frozen proposals, found {proposal_count}")

    registry_count = 0
    for path in (root / "configs" / "v0_5").rglob("registry.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload["manifests"]:
            registry_count += 1
            target = root / row["path"]
            if not target.is_file() or sha256(target) != row["sha256"]:
                failures.append(f"registered manifest mismatch: {row['path']}")
    if registry_count != 32:
        failures.append(f"expected 32 registered manifests, found {registry_count}")

    environment = json.loads((
        root / "configs" / "v0_5" / "environment_rtx4060.json"
    ).read_text(encoding="utf-8"))
    if args.artifact_root:
        artifact_root = Path(args.artifact_root).resolve()
        for checkpoint in environment["checkpoints"]:
            target = artifact_root / checkpoint["relative_path"]
            if not target.is_file() or sha256(target) != checkpoint["sha256"]:
                failures.append(f"checkpoint mismatch: {checkpoint['relative_path']}")
    if args.graphdeco_root:
        graphdeco_root = Path(args.graphdeco_root).resolve()
        for relative, expected in environment["graphdeco_runtime_files"].items():
            target = graphdeco_root / relative
            if not target.is_file() or sha256(target) != expected:
                failures.append(f"Graphdeco runtime mismatch: {relative}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print(
        "PASS: 124 evidence hashes, 108 raw GPU JSON, 7 final rows, "
        "6 figure pairs, 6 proposal identities, 32 manifest hashes"
    )
    if args.artifact_root:
        print("PASS: 2 external checkpoint hashes")
    if args.graphdeco_root:
        print("PASS: 7 retained Graphdeco runtime file hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
