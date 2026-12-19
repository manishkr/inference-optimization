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


def test_toolchain_fingerprint(monkeypatch):
    import build

    for key in ("CUDA_HOME", "CC", "CXX", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        with monkeypatch.context() as env:
            env.delenv(key, raising=False)
            before = build.fingerprint()
            env.setenv(key, "override")
            assert build.fingerprint() != before


def test_optional_driver_metadata(monkeypatch):
    from benchmarks import bench

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", missing)
    assert bench.driver_version() is None


def test_compiler_metadata(tmp_path, monkeypatch):
    import build

    monkeypatch.setattr(build, "TARGET", tmp_path)
    monkeypatch.setattr(build, "COMPILER", tmp_path / "compiler.json")
    (tmp_path / "temp").mkdir()
    (tmp_path / "temp/build.ninja").write_text("nvcc = /custom/bin/nvcc\n")

    def version(cmd, **kwargs):
        assert cmd == ["/custom/bin/nvcc", "--version"]
        return "compiler from custom toolkit\n"

    monkeypatch.setattr(subprocess, "check_output", version)
    build.record_compiler({})
    assert build.compiler_metadata() == {
        "nvcc_command": "/custom/bin/nvcc",
        "nvcc": "compiler from custom toolkit",
    }


def test_info_without_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [root / "bolt.sh", "info"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert "no CUDA device available" in result.stderr
    assert "Traceback" not in result.stderr
