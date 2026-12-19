import torch

import xor_trellis as xt
from xor_trellis import testing as t


def test_correctness(case, seed, device, backends):
    args = t.fixture(case, seed, device)
    expected = t.oracle(*args)
    for backend in backends:
        y = xt.xor_trellis_gemv(*args, backend=backend)
        assert y.shape == (case.b, case.n) and y.dtype == torch.bfloat16
        assert y.is_contiguous() and y.device == args[0].device
        t.check(y, expected, case.k)


def test_sweep(device, backend):
    w = t.sweep().to(device)
    scales = torch.full((2112, 1), 120, device=device, dtype=torch.uint8)
    decoded = t.decode(w, scales)
    for start in range(0, 32, 4):
        x = torch.eye(32, device=device).bfloat16()[start : start + 4]
        y = xt.xor_trellis_gemv(x, w, scales, backend)
        assert torch.equal(y.float(), decoded[:, start : start + 4].T)


def test_scale_extremes(device, backends):
    # State 0x7bc0 at transition 32 selects -0.5 in the fixed stream.
    # With the smallest x and scale this reaches the exact minimum product.
    w = torch.zeros((1, 2, 64), dtype=torch.uint8, device=device)
    w[0, 0, :8] = torch.tensor(list(bytes.fromhex("78563412 f0debc9a")), device=device)
    x = torch.zeros((2, 32), dtype=torch.bfloat16, device=device)
    x[0, 0] = 2**-24
    x[1, 0] = 2**16
    s = torch.ones((16, 1), dtype=torch.uint8, device=device)
    s[3] = 0
    s[4] = 255
    for backend in backends:
        y = xt.xor_trellis_gemv(x, w, s, backend)
        assert y[0, 2].item() == -(2**-42)
        assert y[1, 3].item() == 0
        assert y[1, 4].item() == -6 * 122880 * 2**16
        t.check(y, t.oracle(x, w, s), 32)


def test_bf16_ties_to_even(device, backend):
    # Unit weights. Put the two exactly representable terms in separate
    # scale groups so the two-part launch rounds only after the merge.
    x = torch.zeros((4, 64), device=device, dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([1, 1, -1, -1], device=device)
    x[:, 32] = torch.tensor([1, 3, -1, -3], device=device) / 256
    w = torch.full((1, 4, 64), 255, device=device, dtype=torch.uint8)
    s = torch.full((16, 2), 112, device=device, dtype=torch.uint8)
    expected = torch.tensor(
        [1, 1.015625, -1, -1.015625], device=device, dtype=torch.bfloat16
    )[:, None].expand(4, 16)
    for parts in (1,) if backend == "starter" else (1, 2):
        out = xt._extension().gemv(x, w, s, backend, parts)
        assert torch.equal(out, expected)
