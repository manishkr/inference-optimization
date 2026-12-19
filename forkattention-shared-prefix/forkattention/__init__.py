"""Fused shared-prefix attention for branched questions on CUDA."""
from functools import cache
import importlib.util
import os
from pathlib import Path

import torch

__all__ = ["fork_attention", "best_device", "backend", "available_backends", "partitions"]

_ROOT = Path(__file__).resolve().parents[1]
_BACKENDS = (None, "fast", "starter", "portable")


@cache
def _extension():
    libraries = list((_ROOT / ".build/lib").glob("_forkattention*.so"))
    if len(libraries) != 1:
        raise RuntimeError("CUDA extension not built; run `python build.py` first")
    spec = importlib.util.spec_from_file_location("_forkattention", libraries[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _device_rank(props):
    return (props.major, props.minor, props.multi_processor_count, props.total_memory)


def best_device():
    """The strongest visible GPU, or the one named by FORKATTENTION_DEVICE.

    GPUs are ranked by compute capability, then SM count, then memory, so an
    H100 is chosen over a T4 when both are present.
    """
    override = os.environ.get("FORKATTENTION_DEVICE")
    if override:
        return torch.device(override)
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available")
    index = max(range(torch.cuda.device_count()),
                key=lambda i: _device_rank(torch.cuda.get_device_properties(i)))
    return torch.device("cuda", index)


def _device_index(device):
    device = best_device() if device is None else torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Expected a CUDA device, got {device}")
    return torch.cuda.current_device() if device.index is None else device.index


def backend(device=None):
    """Kernel set ``fork_attention`` uses on a device."""
    return _extension().backend(_device_index(device))


def available_backends(device=None):
    """Kernel sets that can run on a device."""
    return list(_extension().available_backends(_device_index(device)))


def _backend_name(name):
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend {name!r}, expected fast, starter or portable")
    return name or ""


def partitions(batch, branches, length, query_length, hq, hkv, *, device=None, backend=None):
    """Return (prefix partitions, tokens per partition) for the selected launch."""
    return _extension().plan(batch, branches, length, query_length, hq, hkv,
                             _device_index(device), _backend_name(backend), 0, 0)[:2]


def fork_attention(query, shared_k, shared_v, branch_k, branch_v, backend=None):
    """Attend to the shared prefix and causal tokens of each independent branch.

    All inputs are contiguous, 16-byte aligned bfloat16 tensors. Query and output
    have shape [B,R,S,Hq,256], shared K/V [B,Hkv,P,256], branch K/V [B,R,Hkv,S,256].
    The caller guarantees finite elements, |Q| and |K| <= 64, |V| <= 1024 and
    sum(abs(Q*K)) <= 65536 per visible pair. This is a forward-only operator.
    All-CPU arguments are copied to best_device(). CUDA inputs stay on their device.
    """
    name = _backend_name(backend)
    args = (query, shared_k, shared_v, branch_k, branch_v)
    if not all(isinstance(x, torch.Tensor) for x in args):
        raise TypeError("every input must be a torch.Tensor")
    if all(x.device.type == "cpu" for x in args):
        if any(x.layout != torch.strided or not x.is_contiguous() or x.data_ptr() % 16 for x in args):
            raise ValueError("CPU inputs must be contiguous and 16-byte aligned")
        device = best_device()
        _device_index(device)
        args = tuple(x.to(device) for x in args)
    return _extension().attention(*args, name, 0, 0)
