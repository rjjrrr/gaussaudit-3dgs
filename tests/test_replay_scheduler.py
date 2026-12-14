import importlib.util
import json
import os
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1] / "scripts" / "run_frozen_matrix.py")
SPEC = importlib.util.spec_from_file_location("run_frozen_matrix", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_valid_result_requires_full_identity(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({
        "schema_version": "graph_cda_replay.v1",
        "scene": "chair",
        "experiment_branch": "no_op",
        "rollout_seed": 3407,
    }), encoding="utf-8")
    assert MODULE.valid_result(path, "chair", "no_op", 3407)
    assert not MODULE.valid_result(path, "ship", "no_op", 3407)


def test_valid_result_requires_exact_horizon_coverage(tmp_path):
    path = tmp_path / "result.json"
    payload = {
        "schema_version": "graph_cda_replay.v1",
        "scene": "bonsai",
        "experiment_branch": "direct",
        "rollout_seed": 6000,
        "horizon_metrics": [
            {"step": 0}, {"step": 100}, {"step": 500}, {"step": 3000}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert MODULE.valid_result(
        path, "bonsai", "direct", 6000, [100, 500, 3000])
    assert not MODULE.valid_result(
        path, "bonsai", "direct", 6000, [100, 250, 500, 3000])


def test_manifest_is_versioned(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": "wrong"}), encoding="utf-8")
    try:
        MODULE.load_manifest(str(path))
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("invalid manifest was accepted")


def test_expand_path_resolves_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GAUSSAUDIT_TEST_ROOT", str(tmp_path))
    assert MODULE.expand_path(
        "${GAUSSAUDIT_TEST_ROOT}/scene") == str((tmp_path / "scene").resolve())
