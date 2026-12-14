import pytest

from gaussaudit.checkpoint import inspect_checkpoint


def test_inspect_graphdeco_layout(tmp_path):
    torch = pytest.importorskip("torch")
    capture = (
        0,
        torch.zeros(3, 3),
        torch.zeros(3, 1, 1),
        torch.zeros(3, 15, 1),
        torch.zeros(3, 3),
        torch.zeros(3, 4),
        torch.zeros(3, 1),
        torch.zeros(3),
        torch.zeros(3, 1),
        torch.zeros(3, 1),
        {},
        1.0,
    )
    path = tmp_path / "checkpoint.pth"
    torch.save((capture, 3000), path)
    metadata = inspect_checkpoint(str(path))
    assert metadata["iteration"] == 3000
    assert metadata["gaussian_count"] == 3
    assert len(metadata["sha256"]) == 64
