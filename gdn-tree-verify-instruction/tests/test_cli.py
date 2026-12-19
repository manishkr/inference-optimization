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
