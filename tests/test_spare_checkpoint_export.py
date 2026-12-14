import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).parents[1] / "scripts" / "export_spare_checkpoint.py")
SPEC = importlib.util.spec_from_file_location("export_spare_checkpoint", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def capture(torch, *, active=True):
    count = 3
    return (
        0,
        torch.zeros(count, 3),
        torch.zeros(count, 1, 1),
        torch.zeros(count, 15, 1),
        torch.zeros(count, 3),
        torch.zeros(count, 4),
        torch.zeros(count, 1),
        torch.ones(count),
        torch.ones(count, 2) if active else torch.zeros(count, 2),
        torch.ones(count, 1) if active else torch.zeros(count, 1),
        {},
        1.0,
    )


def test_reads_accumulated_runtime_state(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "checkpoint.pth"
    torch.save((capture(torch), 3099), path)
    state, iteration = MODULE.checkpoint_runtime_state(str(path))
    assert iteration == 3099
    assert state.get_xyz.shape == (3, 3)


def test_rejects_reset_statistics(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "checkpoint.pth"
    torch.save((capture(torch, active=False), 3000), path)
    with pytest.raises(ValueError, match="reset"):
        MODULE.checkpoint_runtime_state(str(path))

