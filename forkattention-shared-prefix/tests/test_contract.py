import math

import pytest
import torch

import forkattention as fa
from forkattention.testing import (WIDE_TILE_CASE, Case, check_output, make_inputs, oracle,
                                   performance_cases, sample_rows)


def test_invalid_arguments(device):
    args = make_inputs(Case(1, 2, 15, 7, 8, 2), device=device)
    with pytest.raises(ValueError, match="Unknown backend"):
        fa.fork_attention(*args, backend="unknown")
    for name in {"fast", "starter", "portable"}.difference(fa.available_backends(device)):
        with pytest.raises(RuntimeError, match="unavailable"):
            fa.fork_attention(*args, backend=name)
    for index, x in enumerate(args):
        data = torch.empty(x.numel()+1, dtype=x.dtype, device=device)
        bad = [None, x.float(), x.half(), x.cpu(), x.flatten(), x[..., :-1].contiguous(),
               x.transpose(-1, -2).contiguous().transpose(-1, -2),
               data[1:].view_as(x), x[:0], x._neg_view()]
        if torch.cuda.device_count() > 1:
            bad.append(x.to(f"cuda:{(x.device.index + 1) % torch.cuda.device_count()}"))
        for invalid in bad:
            modified = list(args)
            modified[index] = invalid
            with pytest.raises((RuntimeError, TypeError, ValueError)):
                fa.fork_attention(*modified)
    for axis, wrong in enumerate([9, 65, 16385, 257, 12, 8]):
        shape = [1, 1, 1, 1, 8, 2]
        shape[axis] = wrong
        with pytest.raises(RuntimeError):
            fa.partitions(*shape, device=device)
        shape[axis] = 0
        with pytest.raises(RuntimeError):
            fa.partitions(*shape, device=device)


def test_cpu_transfer(device):
    args = make_inputs(Case(1, 1, 3, 2, 8, 2))
    out = fa.fork_attention(*args)
    assert out.device.index == fa._device_index(device)
    torch.testing.assert_close(out, fa.fork_attention(*(x.to(device) for x in args)), rtol=0, atol=0)


def test_deterministic_launch_count(device, backend):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    # Initialize CUPTI outside the measured calls. The first profiling session
    # can miss the first CUDA launches while the activity collector starts up.
    with torch.profiler.profile():
        torch.cuda.synchronize(device)
    try:
        for length, expected in ((193, 1), (1001, 2)):
            c = Case(1, 1, length, 7, 24, 4)
            xs = make_inputs(c, device=device)
            parts, _ = fa.partitions(*c.dims, device=device, backend=backend)
            assert (parts > 1) == (expected == 2)
            torch.use_deterministic_algorithms(False)
            reference = fa.fork_attention(*xs, backend=backend)
            torch.cuda.synchronize(device)
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            with torch.profiler.profile() as prof:
                out = fa.fork_attention(*xs, backend=backend)
                torch.cuda.synchronize(device)
            launches = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            assert len(launches) == expected, launches
            assert all("fa::" in name for name in launches), launches
            assert torch.are_deterministic_algorithms_enabled()
            assert torch.utils.deterministic.fill_uninitialized_memory
            assert torch.equal(out, reference)
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_nondefault_stream_and_lifetime(device, backend):
    c = Case(1, 2, 513, 7, 16, 4)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        xs = make_inputs(c, device=device)
        initial = [x.clone() for x in xs]
        torch.cuda._sleep(2_000_000)
        xs[2].add_(1)
        first = fa.fork_attention(*xs, backend=backend)
        saved = first.clone()
        again = fa.fork_attention(*xs, backend=backend)
        assert first.data_ptr() != again.data_ptr()
        assert all(first.data_ptr() != x.data_ptr() for x in xs)
        initial[2].add_(1)
        frozen = [x.clone() for x in xs]
        for x in xs:
            x.neg_()
        last = fa.fork_attention(*xs, backend=backend)
        observed = last.clone()
    stream.synchronize()
    assert all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(frozen, initial))
    assert torch.equal(first, again) and torch.equal(first, saved)
    assert torch.equal(observed, last)
    rows = sample_rows(c)
    check_output(first, rows, oracle(initial, rows))
    check_output(last, rows, oracle(xs, rows))
    assert not torch.equal(first, last)


def test_isolation(device, backend):
    c = Case(2, 3, 65, 33, 24, 4)
    xs = make_inputs(c, device=device)
    ids = sample_rows(c)
    # Perturb the entire second branch, and the future of the first branch.
    r, t = ids // (c.s*c.hq) % c.r, ids // c.hq % c.s
    keep = ids[(r == 2) | ((r == 0) & (t <= 16))]
    expected = oracle(xs, keep)
    for x, magnitude in zip(xs[3:], [64, 1024]):
        x[:, 1].fill_(magnitude)
        x[:, 0, :, 17:].fill_(-magnitude)
    check_output(fa.fork_attention(*xs, backend=backend), keep, expected)


def starter_bytes(c, sms):
    tiles = math.ceil(c.s*(c.hq//c.hkv)/64)
    blocks = c.b*c.hkv*c.r*tiles
    want = min(math.ceil(2*sms/blocks), max(1, c.p//256))
    length = math.ceil(c.p/(want*64))*64
    parts = math.ceil(c.p/length)
    return 0 if parts == 1 else blocks*64*parts*1032


def test_planner(device, backends):
    d = fa._device_index(device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    assert fa.backend(device) == backends[0]
    for c in [*performance_cases(), Case(1, 1, 16383, 1, 24, 4), Case(8, 64, 16384, 256, 24, 4)]:
        for name in backends:
            parts, length, temp, limit, base, tr, tokens = fa._extension().plan(*c.dims, d, name, 0, 0)
            assert fa.partitions(*c.dims, device=device, backend=name) == (parts, length)
            assert parts == math.ceil(c.p/length) and length % 64 == 0
            assert base == starter_bytes(c, sms)
            assert limit == max(c.input_bytes, base) + 2**20
            padded = c.b*c.r*c.hkv*math.ceil(c.s*c.hq/(c.hkv*tr))*tr
            assert temp == (parts*padded*1032 if parts > 1 else 0)
            assert temp <= limit
            if name == "starter":
                assert (tr, tokens, temp) == (64, 64, base)
    # A forced split on a large set of queries exceeds even the padded cap.
    c = Case(1, 16, 2049, 96, 24, 4)
    parts, _, temp, limit, *_ = fa._extension().plan(*c.dims, d, "portable", 8, 0)
    assert parts < 8 and temp <= limit


@pytest.mark.parametrize("requested", [0, 1, 3])
def test_split_and_memory(requested, device, backend):
    c = Case(1, 1, 1001, 7, 24, 4)
    args = make_inputs(c, device=device)
    ext = fa._extension()
    parts, length, temp, cap, *_ = ext.plan(*c.dims, fa._device_index(device), backend, requested, 0)
    if requested:
        assert parts == requested
    if parts > 1:
        assert c.p % length
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    out = ext.attention(*args, backend, requested, 0)
    actual = torch.cuda.max_memory_allocated(device) - before - out.numel()*out.element_size()
    assert temp <= actual <= cap
    rows = sample_rows(c)
    check_output(out, rows, oracle(args, rows))


def test_sanitizer(device, backend):
    for c in (Case(1, 1, 193, 7, 24, 4), Case(1, 1, 769, 3, 8, 2), WIDE_TILE_CASE):
        if c == WIDE_TILE_CASE and backend == "fast":
            props = torch.cuda.get_device_properties(device)
            if props.shared_memory_per_block_optin >= 132 * 1024 and props.multi_processor_count <= 272:
                *_, rows, tokens = fa._extension().plan(*c.dims, fa._device_index(device), backend, 0, 0)
                assert rows == 128 and math.ceil(c.p / tokens) >= 3
        xs = make_inputs(c, device=device)
        out = fa.fork_attention(*xs, backend=backend)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()


def test_portable_tiles(device):
    c = Case(1, 2, 1025, 7, 24, 4, "sharp")
    xs = make_inputs(c, device=device)
    rows = sample_rows(c)
    expected = oracle(xs, rows)
    for variant in range(1, 5):
        for count in (1, 3):
            out = fa._extension().attention(*xs, "portable", count, variant)
            check_output(out, rows, expected)


def test_memory_fallback(device):
    # Two partitions would require more memory than the entire input plus slack.
    c = Case(1, 16, 2049, 96, 24, 4)
    d = fa._device_index(device)
    parts, _, temp, *_ = fa._extension().plan(*c.dims, d, "portable", 8, 0)
    assert parts == 1 and temp == 0
