import subprocess
import sys
from pathlib import Path


def test_lazy_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import xor_trellis as x; assert not x._extension.cache_info().currsize",
        ],
        check=True,
    )


def test_cli():
    root = Path(__file__).resolve().parents[1]
    assert "XOR_TRELLIS_DEVICE" in subprocess.check_output(
        [root / "bolt.sh", "help"], text=True
    )
    for flag, total in [("--quick", 5), ("--perf", 24)]:
        assert f"# {total} " in subprocess.check_output(
            [root / "bolt.sh", "cases", flag], text=True
        )


def test_best_device(monkeypatch):
    from types import SimpleNamespace

    import torch

    import xor_trellis as xt

    props = [
        SimpleNamespace(major=7, minor=5, multi_processor_count=40, total_memory=16),
        SimpleNamespace(major=9, minor=0, multi_processor_count=132, total_memory=80),
    ]
    monkeypatch.delenv("XOR_TRELLIS_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(props))
    monkeypatch.setattr(torch.cuda, "get_device_properties", props.__getitem__)
    assert xt.best_device() == torch.device("cuda:1")
    monkeypatch.setenv("XOR_TRELLIS_DEVICE", "cuda:0")
    assert xt.best_device() == torch.device("cuda:0")
