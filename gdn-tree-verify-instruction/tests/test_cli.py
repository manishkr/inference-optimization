import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gdn_tree_verify as gdn


def test_help():
    root = Path(__file__).resolve().parents[1]
    assert "--sanitizer" in subprocess.check_output(
        [root / "bolt.sh", "help"], text=True
    )
    assert "--compare" in subprocess.check_output(
        [sys.executable, root / "benchmarks/bench.py", "--help"], text=True
    )


def test_rank_and_override(monkeypatch):
    def props(major, sms):
        return SimpleNamespace(
            major=major, minor=0, multi_processor_count=sms, total_memory=1
        )

    assert gdn._device_rank(props(9, 1)) > gdn._device_rank(props(7, 40))
    monkeypatch.setenv("GDN_TREE_VERIFY_DEVICE", "cuda:3")
    assert gdn.best_device().index == 3


def test_optimized_python_validation():
    root = Path(__file__).resolve().parents[1]
    program = """
import torch
from gdn_tree_verify.testing import check, NumericalError

ref = torch.zeros(3, dtype=torch.double)
out = torch.tensor([float("nan"), 1, 0], dtype=torch.bfloat16)
try:
    check(out, ref)
except NumericalError as exc:
    if exc.report["failures"] != 2:
        raise RuntimeError(exc.report)
else:
    raise RuntimeError("Invalid sample accepted")
try:
    check(ref, ref)
except ValueError:
    pass
else:
    raise RuntimeError("Wrong dtype accepted")
"""
    subprocess.run([sys.executable, "-O", "-c", program], cwd=root, check=True)
