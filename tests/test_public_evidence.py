import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]


RESULT_ROOT = ROOT / "results" / "v0_5"


def test_final_table_matches_conservative_decisions():
    with (RESULT_ROOT / "final_results.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    accepted = {(row["scene"], row["provider"], row["operation"])
                for row in rows if row["decision"] == "accept"}
    assert accepted == {
        ("bonsai", "spare", "clone"),
        ("bonsai", "gradient", "clone"),
    }
    for row in rows:
        margin = float(row["worst_psnr_gain_db"]) - float(row["noise_floor_db"])
        assert (margin > 0) == (row["decision"] == "accept")
        assert row["loo_stable"] == "True"


def test_every_final_evidence_file_is_hashed():
    manifest = RESULT_ROOT / "EVIDENCE_SHA256.txt"
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        entries[path] = digest
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in RESULT_ROOT.rglob("*")
        if path.is_file() and path != manifest
    }
    assert set(entries) == actual
    for relative, expected in entries.items():
        observed = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert observed == expected
