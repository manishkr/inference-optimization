"""Check explicit validation modes before a test or sanitizer process can run."""
import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("mode", ["--gpu", "--full", "--sanitizer"])
def test_gpu_validation_requires_visible_device(mode):
    # Collection alone is sufficient to exercise the preflight. It also prevents
    # recursive execution of this test if the full-suite check ever regresses.
    result = subprocess.run(
        ["./bolt.sh", "test", mode, "--collect-only", "-q"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0, result.stdout
    assert "requires a visible CUDA device" in result.stderr, result.stderr
