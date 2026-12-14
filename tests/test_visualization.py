import subprocess
import sys

import pytest


pytest.importorskip("matplotlib")


def test_cpu_paper_figures(tmp_path):
    architecture = tmp_path / "architecture.png"
    drift = tmp_path / "drift.png"
    code = f"""
from gaussaudit.calibration import calibrate_noise, compare_noise_thresholds
from gaussaudit.visualization import save_architecture_diagram, save_runtime_drift_distribution
save_architecture_diagram(r'{architecture}')
report = compare_noise_thresholds(calibrate_noise([0.001, 0.002, 0.003]), [{{'action': 'a', 'effects_db': [0.01, 0.02]}}])
save_runtime_drift_distribution(report, r'{drift}')
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    for path in (architecture, architecture.with_suffix(".pdf"),
                 drift, drift.with_suffix(".pdf")):
        assert path.is_file()
        assert path.stat().st_size > 100
