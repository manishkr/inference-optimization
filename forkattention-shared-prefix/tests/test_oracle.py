from types import SimpleNamespace

import pytest
import torch

import forkattention as fa
from forkattention.testing import (BRANCHES, HEADS, PATTERNS, PREFIX, QUESTIONS, WIDE_TILE_CASE, Case,
                                   check_output, correctness_cases, make_inputs, oracle,
                                   performance_cases, quick_cases, sample_rows, validate_inputs)


def test_cases():
    cases = correctness_cases()
    assert WIDE_TILE_CASE in cases
    assert set(PREFIX) <= {c.p for c in cases}
    assert set(QUESTIONS) <= {c.s for c in cases}
    assert {1, 2, 3, 8} <= {c.b for c in cases}
    assert all(any(c.r == r and (c.hq, c.hkv) == h for c in cases) for r in BRANCHES for h in HEADS)
    assert len(quick_cases()) == 5
    assert len({c.name for c in performance_cases()}) == 24
    assert {c.pattern for c in cases} == set(PATTERNS)
    for c in performance_cases():
        assert c.input_bytes <= 2**30
        assert c.flops == 1024*c.b*c.r*c.hq*sum(c.p+i+1 for i in range(c.s))


def test_selection():
    c = Case(8, 64, 1, 256, 24, 4)
    rows = sample_rows(c)
    selected = torch.zeros(c.b*c.r*c.s*c.hq, dtype=torch.bool)
    selected[rows] = True
    assert len(rows) > 8192
    assert selected.view(c.b, c.r, c.s, c.hq)[:, :, [0, 128, 255]].all()
    assert len(sample_rows(Case(1, 1, 1, 1, 8, 2))) == 8


def test_gpu_ranking(monkeypatch):
    props = [SimpleNamespace(major=m, minor=n, multi_processor_count=s, total_memory=b)
             for m, n, s, b in [(7, 5, 40, 16), (9, 0, 120, 80), (9, 0, 132, 80)]]
    monkeypatch.delenv("FORKATTENTION_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(props))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props[i])
    assert fa.best_device() == torch.device("cuda:2")
    monkeypatch.setenv("FORKATTENTION_DEVICE", "cuda:0")
    assert fa.best_device() == torch.device("cuda:0")


def literal(xs, row):
    q, sk, sv, bk, bv = (x.double() for x in xs)
    b, r, t, h = torch.unravel_index(torch.tensor(row), q.shape[:-1])
    kv = h // (q.size(-2) // sk.size(1))
    key = torch.cat((sk[b, kv], bk[b, r, kv, :t+1]))
    val = torch.cat((sv[b, kv], bv[b, r, kv, :t+1]))
    terms = key * q[b, r, t, h]
    prob = (terms.sum(1) / 16).softmax(0)[:, None]
    ref = (prob * val).sum(0)
    w = (prob * val.abs()).sum(0)
    dn = (prob * (1+terms.abs().sum(1, keepdim=True)/16) * (val-ref).abs()).sum(0)
    u = 2**-126 * (1 + (1+val.abs()).sum(0))
    return ref, u + 2**-7 * (ref.abs() + w) + 2**-14 * dn


@pytest.mark.parametrize("pattern", PATTERNS)
def test_oracle(pattern):
    xs = make_inputs(Case(2, 3, 17, 7, 24, 4, pattern))
    rows = torch.tensor([0, 1, 3, 6, 12, 49, 132, 167, 204, 500, 796, 1007])
    ref, bound = oracle(xs, rows, row_chunk=2, token_chunk=4)
    expected = [literal(xs, row.item()) for row in rows]
    for actual, values in zip((ref, bound), zip(*expected)):
        torch.testing.assert_close(actual, torch.stack(values), atol=1e-48, rtol=1e-11)
    assert ((ref.bfloat16().double() - ref).abs() <= bound).all()


@pytest.mark.parametrize("kind", ["score_mid", "value_mid", "deep", "weight_fp8", "heavy"])
def test_precision_regressions(kind):
    xs = make_inputs(Case(1, 1, 256, 1, 8, 2, kind))
    q, sk, sv, bk, bv = (x.double() for x in xs)
    k = torch.cat([sk[0, 0], bk[0, 0, 0]])
    v = torch.cat([sv[0, 0], bv[0, 0, 0]])
    logits = k @ q[0, 0, 0, 0] / 16
    if kind == "score_mid":
        logits = logits.half().double()
    if kind == "value_mid":
        v = v.to(torch.float8_e4m3fn).double()
    weights = (logits-logits.max()).exp()
    if kind == "deep":
        weights = weights.half().double()
    elif kind == "weight_fp8":
        weights = weights.to(torch.float8_e4m3fn).double()
    elif kind == "heavy":
        weights[weights < 2**-12] = 0
    wrong = (weights @ v / weights.sum()).bfloat16().expand_as(xs[0])
    rows = torch.tensor([0])
    with pytest.raises(AssertionError, match="error/bound"):
        check_output(wrong, rows, oracle(xs, rows))


def test_preconditions():
    xs = make_inputs(Case(1, 1, 1, 1, 8, 2))
    xs[0].fill_(64)
    xs[1].fill_(64)
    with pytest.raises(ValueError):
        validate_inputs(xs)
    xs[0].zero_()
    xs[4].fill_(float("nan"))
    with pytest.raises(ValueError):
        validate_inputs(xs)


def test_uniform_visible_mean():
    c = Case(1, 2, 19, 5, 24, 4, "uniform")
    xs = make_inputs(c)
    _, _, sv, _, bv = xs
    ref, _ = oracle(xs, row_chunk=31, token_chunk=3)
    for r in range(c.r):
        for t in range(c.s):
            v = torch.cat([sv[0], bv[0, r, :, :t+1]], 1).double()
            expected = v.mean(1).repeat_interleave(c.hq // c.hkv, dim=0)
            torch.testing.assert_close(ref.view_as(xs[0])[0, r, t], expected)


def test_underflow_allowance():
    c = Case(1, 1, 2, 1, 8, 2, "underflow")
    xs = make_inputs(c)
    ref, bound = oracle(xs)
    # exp(-93) times 1024 is visible in FP64 but the weight rounds to zero in BF16.
    assert (ref > 2**-126).all() and (ref <= bound).all()
    assert (ref > bound - (1 + 3 + 1024) * 2.0**-126).all()


def test_bf16_weight_midpoints():
    c = Case(1, 1, 128, 1, 8, 2, "weight_bf16")
    xs = make_inputs(c)
    q, sk, sv, bk, bv = (x.double() for x in xs)
    k = torch.cat([sk[0, 0], bk[0, 0, 0]])
    v = torch.cat([sv[0, 0], bv[0, 0, 0]])
    w = (k @ q[0, 0, 0, 0] / 16).exp()
    assert 0.5 + 2**-9 < w[1] < w[2] < 0.5 + 3*2**-9
    approx = (w.bfloat16().double() @ v / w.sum()).bfloat16().expand_as(xs[0])
    rows = torch.tensor([0])
    assert 0.1 < check_output(approx, rows, oracle(xs, rows)) <= 1
