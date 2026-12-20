"""Forward-only Gated DeltaNet tree verification."""

import importlib.util
import os
from functools import cache
from pathlib import Path

import torch

__all__ = [
    "available_backends",
    "backend",
    "best_device",
    "gdn_tree_verify",
]

_ROOT = Path(__file__).resolve().parents[1]


@cache
def _extension():
    libraries = list((_ROOT / ".build/lib").glob("_gdn_tree_verify*.so"))
    if len(libraries) != 1:
        raise RuntimeError("CUDA extension not built; run `python build.py` first")
    spec = importlib.util.spec_from_file_location("_gdn_tree_verify", libraries[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _device_rank(props):
    return (props.major, props.minor, props.multi_processor_count, props.total_memory)


def best_device():
    """The strongest visible GPU, or the one named by GDN_TREE_VERIFY_DEVICE.

    GPUs are ranked by compute capability, then SM count, then memory, so an
    H100 is chosen over a T4 when both are present.
    """
    override = os.environ.get("GDN_TREE_VERIFY_DEVICE")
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


_MODES = ("reference", "starter", "dense", "path", "global", "fast")


@cache
def _supported(index):
    props = torch.cuda.get_device_properties(index)
    sm = 10 * props.major + props.minor
    archs = _extension().archs
    if not (sm >= max(archs) or any(a // 10 == props.major and a <= sm for a in archs)):
        raise RuntimeError(f"No compiled kernel for SM{sm}")
    return ("reference", "starter", "portable") + (
        ("fast",) if sm >= 80 and max(archs) >= 80 else ()
    )


def available_backends(device=None):
    return list(_supported(_device_index(device)))


def backend(device=None):
    # Only enable automatic native fusion after runtime qualification.
    _supported(_device_index(device))
    return "portable"


def _select(device, n, name, h):
    if name is None:
        name = backend(device)
    if name not in available_backends(device):
        raise ValueError(f"Unavailable backend {name!r}")
    if name == "portable":
        name = "dense" if (h, n) == (48, 32) else "global"
    return _MODES.index(name)


def gdn_tree_verify(initial_state, parent, q, k, v, alpha, beta, backend=None):
    """Compute post-update BF16 outputs for every node on the current CUDA stream."""
    args = initial_state, parent, q, k, v, alpha, beta
    if any(not isinstance(t, torch.Tensor) for t in args):
        raise TypeError("expected seven tensors")
    if any(
        t.device != initial_state.device
        or t.layout != torch.strided
        or not t.is_contiguous()
        or t.is_neg()
        for t in args
    ):
        raise ValueError("expected contiguous tensors on one device")
    if initial_state.ndim != 4 or parent.ndim != 1:
        raise ValueError("invalid state or parent rank")
    n, h = parent.numel(), initial_state.size(1)
    if initial_state.device.type == "cpu":
        shapes = [
            (1, h, 128, 128),
            (n,),
            (1, 16, n, 128),
            (1, 16, n, 128),
            (1, h, n, 128),
            (1, h, n),
            (1, h, n),
        ]
        types = [torch.float, torch.int32] + [torch.bfloat16] * 3 + [torch.float] * 2
        if (
            h not in (16, 32, 48)
            or n not in (8, 16, 32, 64)
            or any(
                t.shape != shape or t.dtype != dtype
                for t, shape, dtype in zip(args, shapes, types)
            )
        ):
            raise ValueError("unsupported CPU tensor metadata")
        device = best_device()
        _device_index(device)
        args = tuple(t.to(device) for t in args)
    mode = _select(args[0].device, n, backend, h)
    return _extension().verify(args, mode, False)[0]
