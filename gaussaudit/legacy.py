"""Bridge the clean CLI to the already validated process-isolated GPU runner."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def run_legacy_audit(root: str, arguments: list[str]) -> int:
    script = Path(root).resolve() / "audit_densification.py"
    if not script.is_file():
        raise ValueError("legacy root has no audit_densification.py")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [
        str(script.parent), environment.get("PYTHONPATH", "")]))
    completed = subprocess.run(
        [sys.executable, str(script), *arguments],
        cwd=str(script.parent),
        env=environment,
        check=False,
    )
    return int(completed.returncode)

