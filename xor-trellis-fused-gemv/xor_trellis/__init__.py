"""Fused XOR-Trellis GEMV on CUDA."""

import importlib.util
import os
from functools import cache
from pathlib import Path

import torch

__all__ = [
    "available_backends",
    "backend",
    "best_device",
    "partitions",
    "xor_trellis_gemv",
]

_ROOT = Path(__file__).resolve().parents[1]
_BACKENDS = (None, "fast", "starter", "portable")


@cache
def _extension():
    libraries = list((_ROOT / ".build/lib").glob("_xor_trellis*.so"))
    if len(libraries) != 1:
        raise RuntimeError("CUDA extension not built; run `python build.py` first")
    spec = importlib.util.spec_from_file_location("_xor_trellis", libraries[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _device_rank(props):
    return (props.major, props.minor, props.multi_processor_count, props.total_memory)


def best_device():
    """The strongest visible GPU, or the one named by XOR_TRELLIS_DEVICE.

    GPUs are ranked by compute capability, then SM count, then memory, so an
    H100 is chosen over a T4 when both are present.
    """
    override = os.environ.get("XOR_TRELLIS_DEVICE")
    if override:
        return torch.device(override)
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available")
    index = max(
        range(torch.cuda.device_count()),
        key=lambda i: _device_rank(torch.cuda.get_device_properties(i)),
    )
    return torch.device("cuda", index)


def _device_index(device):
    device = best_device() if device is None else torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Expected a CUDA device, got {device}")
    return torch.cuda.current_device() if device.index is None else device.index


def backend(device=None):
    """Kernel set ``xor_trellis_gemv`` uses on a device."""
    return _extension().backend(_device_index(device))


def available_backends(device=None):
    """Kernel sets that can run on a device."""
    return list(_extension().available_backends(_device_index(device)))


def _backend_name(name):
    if name not in _BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}, expected fast, starter or portable"
        )
    return name or ""


def partitions(batch, n, k, *, device=None, backend=None):
    """Return (partition count, maximum 32-column groups per partition)."""
    return _extension().plan(
        batch, n, k, _device_index(device), _backend_name(backend), 0
    )[:2]


def xor_trellis_gemv(x, packed_weights, scales, backend=None):
    """Fused forward-only BF16 x[B,K] times packed W[N,K] transposed.

    All inputs must be contiguous and 16-byte aligned on one CUDA device
    or all on CPU (copied to best_device). Caller guarantees finite x with
    each nonzero magnitude in [2**-24, 2**16]. Returns new CUDA BF16 [B,N].
    """
    args = x, packed_weights, scales
    name = _backend_name(backend)
    if not all(isinstance(t, torch.Tensor) for t in args):
        raise TypeError("expected three tensors")
    if all(t.device.type == "cpu" for t in args):
        if any(
            t.layout != torch.strided or not t.is_contiguous() or t.data_ptr() % 16
            for t in args
        ):
            raise ValueError("expected contiguous, 16-byte aligned inputs")
        device = best_device()
        _device_index(device)
        args = tuple(t.to(device) for t in args)
    return _extension().gemv(*args, name, 0)
