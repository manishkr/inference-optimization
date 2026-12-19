import pytest
import torch

from xor_trellis import testing as t


def test_golden():
    tile = bytes.fromhex("78563412 f0debc9a") + bytes(52) + bytes.fromhex("efbeadde")
    states = t.states(torch.tensor(list(tile), dtype=torch.uint8)).flatten()
    values = t.payloads(states)
    for i, s, v in [
        (0, 0xFBBC, -6),
        (1, 0xEEF1, 6),
        (6, 0xC48D, -3),
        (7, 0x1234, -1),
        (15, 0x5678, 6),
        (16, 0x59E2, 1),
        (17, 0x6789, 2),
        (31, 0xDEF0, 0),
        (32, 0x7BC0, -0.5),
        (255, 0xBEEF, -4),
    ]:
        assert t.scalar_decode(tile, i) == (s, v)
        assert states[i] == s and values[i] == v


def test_all_states():
    w = t.sweep()
    states = t.states(w)
    assert states.unique().numel() == 65536
    expected = [
        t.scalar_decode(bytes(row), i)
        for row in w.reshape(-1, 64).tolist()
        for i in range(256)
    ]
    ids, values = zip(*expected)
    assert states.flatten().tolist() == list(ids)
    assert t.payloads(states).flatten().tolist() == list(values)


def test_scales():
    result = t.scales_float(torch.arange(256)).tolist()
    assert result == [t.scale(c) for c in range(256)]
    assert [result[i] for i in (0, 1, 7, 8, 120, 248, 255)] == [
        0,
        2**-17,
        7 * 2**-17,
        2**-14,
        1,
        65536,
        122880,
    ]


@pytest.mark.parametrize("byte,value", [(0, -6), (85, 0), (170, -1.5), (255, 2)])
def test_constant(byte, value):
    args = t.fixture(t.Case(1, 16, 32, str(byte)), 100, "cpu")
    assert (t.decode(*args[1:]) == value).all()
    t.check(t.reference(*args), t.oracle(*args), 32)


def test_precision():
    x, w, s = t.fixture(t.Case(1, 16, 96, "pairs"), 100, "cpu")
    products = x.double() * t.decode(w, s)
    with pytest.raises(AssertionError):
        t.check(products.bfloat16().float().sum(-1).bfloat16(), t.oracle(x, w, s), 96)
    with pytest.raises(AssertionError):
        t.check(torch.tensor([1e-30]), (torch.zeros(1), torch.zeros(1)), 32768)


def test_cases():
    assert len(set(t.performance_cases())) == 24
    assert set(t.quick_cases()) & set(t.performance_cases()) == set(
        t.quick_cases()[-2:]
    )
    for c in t.correctness_cases()[:3]:
        assert all(
            torch.equal(a, b)
            for a, b in zip(t.fixture(c, 100, "cpu"), t.fixture(c, 100, "cpu"))
        )
