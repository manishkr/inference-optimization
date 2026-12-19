import pytest
import torch

import gdn_tree_verify as gdn
from gdn_tree_verify.testing import Case, check, inputs, oracle, profile_call


def offset(t):
    return (
        torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)[1:]
        .view_as(t)
        .copy_(t)
    )


@pytest.mark.parametrize(("h", "n"), [(16, 8), (16, 64), (48, 32)])
def test_sanitizer(device, backend, h, n):
    x = list(map(offset, inputs(Case(h, n, "forest16"), 100, device)))
    x[3] = x[2]
    if h == 16:
        x[4] = x[2]
    if h == 48 and backend == "portable":
        assert gdn._MODES[gdn._select(device, n, backend, h)] == "dense"
    y = gdn.gdn_tree_verify(*x, backend=backend)
    check(y, oracle(x))


@pytest.mark.parametrize("h", [16, 32, 48])
@pytest.mark.parametrize("n", [8, 16, 32, 64])
def test_resources(device, backend, h, n):
    x = inputs(Case(h, n, "binary"), 100, device)
    mode = gdn._select(device, n, backend, h)
    graph, y, meta = profile_call(
        lambda: gdn.gdn_tree_verify(*x, backend=backend), device, mode, n
    )
    assert len(meta["kernels"]) == meta["launches"] <= 8
    for kernel in meta["kernels"]:
        assert kernel["blocks_per_sm"] >= 1 and kernel["registers"] > 0
        assert (
            kernel["shared_bytes"]
            == kernel["static_shared_bytes"] + kernel["dynamic_shared_bytes"]
        )
    if backend == "portable":
        assert [k["name"] for k in meta["kernels"]] == ["producer_fused", "solve"]
    y.fill_(float("nan"))
    graph.replay()
    check(y, oracle(x))


def test_offsets_and_reuse(device, backend):
    x = list(inputs(Case(32, 16, "binary"), 100, device))

    def call():
        return gdn.gdn_tree_verify(*x, backend=backend)

    saved = [t.clone() for t in x]
    y = call()
    before = y.clone()
    for i, t in enumerate(x):
        x[i] = offset(t)
        assert torch.equal(call(), before)
        x[i] = t
    for t, old in zip(x, saved):
        assert torch.equal(t, old)
    x[1][-1] = -1
    z = call()
    check(z, oracle(x))
    assert torch.equal(y, before) and y.data_ptr() != z.data_ptr()
    assert all(t.data_ptr() != z.data_ptr() for t in x)


def test_capture(device, backend):
    x = inputs(Case(48, 64, "roots"), 100, device)
    graph, y, _ = profile_call(
        lambda: gdn.gdn_tree_verify(*x, backend=backend),
        device,
        gdn._select(device, 64, backend, 48),
        64,
    )
    for seed, f in enumerate(["roots", "binary", "forest16", "roots"]):
        for dst, src in zip(x, inputs(Case(48, 64, f), seed, device)):
            dst.copy_(src)
        y.fill_(float("nan"))
        graph.replay()
        check(y, oracle(x))


def test_streams(device, backend):
    jobs = []
    for i in range(2):
        stream = torch.cuda.Stream(device)
        with torch.cuda.stream(stream):
            x = inputs(Case(32, 32, "random"), i, device)
            y = gdn.gdn_tree_verify(*x, backend=backend).clone()
            jobs.append((stream, x, y))
    for stream, x, y in jobs:
        torch.cuda.current_stream(device).wait_stream(stream)
        check(y, oracle(x))


def test_contract(device):
    x = list(inputs(Case(16, 8, "binary"), 100, device))
    for i, t in enumerate(x):
        for bad in (
            t.cpu(),
            t.double(),
            t.flatten()[1:],
            t.unsqueeze(0),
            torch.stack([t, t], -1)[..., 0],
        ):
            with pytest.raises((ValueError, RuntimeError)):
                gdn.gdn_tree_verify(*x[:i], bad, *x[i + 1 :])
    with pytest.raises(ValueError):
        gdn.gdn_tree_verify(*x, backend="unknown")
    cpu = tuple(t.cpu() for t in x)
    check(gdn.gdn_tree_verify(*cpu), oracle(x))


def test_head_isolation(device):
    x = inputs(Case(48, 16, "binary"), 100, device)
    y = gdn.gdn_tree_verify(*x)
    x[4][:, 1].zero_()
    z = gdn.gdn_tree_verify(*x)
    assert torch.equal(y[:, 0], z[:, 0]) and torch.equal(y[:, 2:], z[:, 2:])
    assert not torch.equal(y[:, 1], z[:, 1])
