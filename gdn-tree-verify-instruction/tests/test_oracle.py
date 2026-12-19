import pytest
import torch

from gdn_tree_verify.testing import (
    Case,
    correctness_cases,
    errors,
    inputs,
    oracle,
    parents,
    performance_cases,
)


def setup_module():
    torch.set_num_threads(2)


def test_grid():
    assert len(set(performance_cases())) == 16
    for c in correctness_cases(True):
        depth = []
        for i, p in enumerate(parents(c.n, c.family, 100)):
            assert -1 <= p < i
            depth.append(1 if p < 0 else depth[p] + 1)
        assert max(depth) <= 16
        if c.n >= 32 and c.family in ("trunk8", "trunk16", "forest16"):
            assert max(depth) == (8 if c.family == "trunk8" else 16)


def test_fixtures():
    for c in correctness_cases(True):
        if (c.h, c.n) != (16, 8):
            continue
        s, _p, q, k, v, a, b = inputs(c)
        for t in (q, k):
            assert t.double().norm(dim=-1).max() <= 1.01
        for t in (s, v, a, b):
            assert t.abs().max() <= 1
        assert min(a.min(), b.min()) >= 0


def test_orientation_and_parent():
    x = inputs(Case(16, 8, "roots"))
    s, p, q, k, v, a, b = x
    s.zero_()
    s[:, :, 2, 5] = 0.25
    k.zero_()
    k[..., 2] = 1
    q.copy_(k)
    v.zero_()
    v[..., 7] = 1
    a.fill_(1)
    b.zero_()
    a[:, :, 0] = 0
    b[:, :, 0] = 1
    p[1] = 0
    y = oracle(x)
    assert (y[:, :, :2, 7] == 1).all() and (y[:, :, 2:, 5] == 0.25).all()
    assert (y[:, :, :2, 5] == 0).all()
    # Dropping the parent or emitting the previous state changes the basis output.
    p[1] = -1
    assert errors(oracle(x), y)["rho"] > 2
    assert errors(s[:, :, 2, :].unsqueeze(2).expand_as(y), y)["rho"] > 2


@pytest.mark.parametrize("kind", ["bf16", "fp16", "tf32"])
def test_state_mutants(kind):
    x = inputs(Case(16, 8, "roots", "state"))
    r = oracle(x)
    s = x[0]
    if kind == "tf32":
        s.copy_((s * 2048).round() / 2048)
    else:
        s.copy_(s.to(torch.float16 if kind == "fp16" else torch.bfloat16))
    assert errors(oracle(x), r)["rho"] >= 2


def test_projection_and_split():
    x = inputs(Case(16, 8, "forest16", "mixed"))
    s = x[0]
    r = oracle(x)
    for dtype in (torch.float16, torch.bfloat16):
        scale = 16384 if dtype == torch.float16 else 1
        rem = s.clone()
        for _ in range(2):
            rem -= (rem * scale).to(dtype).float() / scale
        assert rem.abs().max() <= 2**-18
        assert errors(oracle((s - rem, *x[1:])).bfloat16(), r)["failures"] == 0


@pytest.mark.parametrize("kind", ["diagonal_gram", "pseudo"])
def test_root_mutants(kind):
    x = inputs(Case(16, 8, "roots", "cancel" if kind == "diagonal_gram" else "repeat"))
    s, _p, q, k, v, a, b = [t.double() for t in x]
    coeff = (q * k).sum(-1, keepdim=True)
    u = b[..., None] * (v - a[..., None] * (k @ s))
    if kind == "diagonal_gram":
        coeff = coeff.bfloat16().double()
    else:
        u = u.bfloat16().double()
    y = a[..., None] * (q @ s) + coeff * u
    assert errors(y.bfloat16(), oracle(x))["rho"] > 2


def test_ancestor_decay_mutant():
    # Orthogonal writes make the two pseudo-values independent of decay.
    # At node 2 the attenuated root write cancels the local write.
    x = inputs(Case(16, 8, "chain3", "ancestor"))
    _, _, _, _, v, a, b = x
    ref = oracle(x)[:, :, 2]
    decay = a[:, :, 1] * a[:, :, 2]
    local = b[:, :, 2, None].double() * v[:, :, 2].double()

    def output(coefficient):
        return (
            0.5 * (coefficient.double()[..., None] * v[:, :, 0].double() + local)
        ).bfloat16()

    assert errors(output(decay), ref)["failures"] == 0
    assert errors(output(decay.bfloat16()), ref)["rho"] > 2


@pytest.mark.parametrize("h", [32, 48])
def test_wrong_head_mapping(h):
    x = inputs(Case(h, 8, "forest16"))
    s, p, q, k, v, a, b = x
    # Each consecutive block of 16 value heads incorrectly restarts Q/K at 0.
    # Keep state, values and gates in their original order.
    wrong = []
    for start in range(0, h, 16):
        heads = slice(start, start + 16)
        wrong.append(
            oracle((s[:, heads], p, q, k, v[:, heads], a[:, heads], b[:, heads]))
        )
    ref = oracle(x)
    mutant = torch.cat(wrong, dim=1)
    assert torch.equal(mutant[:, 0], ref[:, 0])
    assert errors(mutant.bfloat16(), ref)["rho"] > 2


def test_missing_decay():
    x = inputs(Case(48, 8, "forest16"))
    y = oracle(x)
    x[5].fill_(1)
    assert errors(oracle(x), y)["rho"] > 2
