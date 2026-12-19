import pytest
import torch

import xor_trellis as xt
from xor_trellis import testing as t


def small(device):
    return t.fixture(t.Case(3, 48, 96), 100, device)


def offset(tensor, n):
    buf = tensor.new_empty(tensor.numel() + n)
    return buf[n:].view_as(tensor).copy_(tensor)


def test_validation(device):
    args = small(device)
    for i, v in enumerate(args):
        for bad in [
            offset(v, 1),
            v.float(),
            v.flatten(),
            v.transpose(0, 1),
            v.cpu(),
            v[:-1] if i else v[:0],
        ]:
            invalid = list(args)
            invalid[i] = bad
            with pytest.raises(RuntimeError):
                xt.xor_trellis_gemv(*invalid)
    for shape in [
        (0, 16, 32),
        (5, 16, 32),
        (1, 17, 32),
        (4, 16, 48),
        (1, 32784, 32),
        (2, 16, 32800),
    ]:
        with pytest.raises(RuntimeError):
            xt.partitions(*shape, device=device)
    with pytest.raises(ValueError):
        xt.xor_trellis_gemv(*args, backend="other")
    for name in {"portable", "fast", "starter"} - set(xt.available_backends(device)):
        with pytest.raises(RuntimeError):
            xt.xor_trellis_gemv(*args, backend=name)
    y = xt.xor_trellis_gemv(*(v.cpu() for v in args))
    t.check(y, t.oracle(*args), 96)


def test_sanitizer_stream(device, backend):
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        args = [offset(v, 16) for v in small(device)]
        saved = [v.clone() for v in args]
        run = lambda: xt.xor_trellis_gemv(*args, backend=backend)
        first = run()
        snapshot = first.clone()
        again = run()
        assert first.data_ptr() != again.data_ptr()
        assert torch.equal(snapshot, again)
        assert all(torch.equal(v, z) for v, z in zip(args, saved))
        t.check(first, t.oracle(*saved), 96)
        args[0].neg_()
        args[1].fill_(255)
        args[2].fill_(120)
        changed = run()
        t.check(changed, t.oracle(*args), 96)
        assert torch.equal(snapshot, first)


def test_sanitizer_partitions(device, backend):
    dims = (4, 48, 32 * 37)
    args = t.fixture(t.Case(*dims), 100, device)
    expected = t.oracle(*args)
    ext = xt._extension()
    index = xt._device_index(device)
    assert (
        xt.partitions(*dims, device=device, backend=backend)
        == ext.plan(*dims, index, backend, 0)[:2]
    )
    for p in range(1, 2 if backend == "starter" else 17):
        parts, width, size, cap = ext.plan(*dims, index, backend, p)
        assert parts == p and width == (37 + p - 1) // p
        assert size == (0 if p == 1 else 4 * p * 4 * 48)
        assert size <= cap == 64 * 4 * 48
        t.check(ext.gemv(*args, backend, p), expected, dims[-1])
    with pytest.raises(RuntimeError):
        ext.gemv(*args, backend, 2 if backend == "starter" else 17)


def test_graph(device, backend):
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        args = small(device)
        for _ in range(3):
            xt.xor_trellis_gemv(*args, backend=backend)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = xt.xor_trellis_gemv(*args, backend=backend)
        for code in (0, 255):
            args[2].fill_(code)
            graph.replay()
            t.check(out, t.oracle(*args), 96)
