import pytest
import torch

import gdn_tree_verify as gdn
from gdn_tree_verify.testing import Case, check, inputs, oracle


def test_all_outputs(device, backends, case, seed):
    x = inputs(case, seed, device)
    ref = oracle(x)
    for name in backends:
        y = gdn.gdn_tree_verify(*x, backend=name)
        check(y, ref)
        if case.pattern in ("zero_q", "zero_sv"):
            assert y.count_nonzero() == 0


@pytest.mark.parametrize(
    "pattern", ["random", "cancel", "reset", "reconstruct", "boundary", "small"]
)
def test_intermediates(device, pattern, record_property):
    h, n = 48, 32
    x = inputs(Case(h, n, "trunk16", pattern), 100, device)
    r, u = oracle(x, True)
    s, p, q, k, _v, a, _b = [t.double() for t in x]
    q, k = q[0], k[0]
    decay = torch.empty_like(a[0])
    c = torch.zeros(h, n, n, dtype=torch.double, device=device)
    for i, j in enumerate(p.tolist()):
        decay[:, i] = a[0, :, i] * (1 if j < 0 else decay[:, int(j)])
        if j >= 0:
            c[:, i] = c[:, int(j)] * a[0, :, i, None]
        c[:, i, i] = 1
    expected = [
        k.repeat_interleave(3, 0) @ s[0],
        q.repeat_interleave(3, 0) @ s[0],
        k @ k.mT,
        q @ k.mT,
        c,
        decay,
    ]
    for mode in [1, 2, 3, 4]:
        y, tmp, diag = gdn._extension().verify(x, mode, True)
        check(y, r)
        offset = 0
        for name, ref in zip(["pk", "pq", "kk", "qk", "path", "decay"], expected):
            value = tmp[offset : offset + ref.numel()].view_as(ref)
            offset += ref.numel()
            record_property(f"{mode}_{name}", (value - ref).abs().max().item())
            torch.testing.assert_close(value.double(), ref, atol=5e-5, rtol=1e-5)
        torch.testing.assert_close(diag[1].view_as(u).double(), u, atol=6e-5, rtol=1e-5)
        for name, t in [("compute", diag[0].view_as(r)), ("final", y)]:
            record_property(f"{mode}_{name}", (t - r).abs().max().item())
        assert torch.equal(diag[0].view_as(r).bfloat16(), y)
