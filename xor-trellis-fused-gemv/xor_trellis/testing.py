"""Independent reference decoders and reproducible workloads."""

from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

SHAPES = [
    (4096, 4096),
    (14336, 4096),
    (4096, 14336),
    (11008, 4096),
    (4096, 11008),
    (8192, 8192),
    (28672, 8192),
    (8192, 28672),
]
PALETTE = ((-6, -1.5, 0, 2), (-4, -1, 0.5, 3), (-3, -0.5, 1, 4), (-2, 0, 1.5, 6))


@dataclass(frozen=True)
class Case:
    b: int
    n: int
    k: int
    kind: str = "realistic"

    @property
    def dims(self):
        return self.b, self.n, self.k

    @property
    def name(self):
        return f"{self.kind}-B{self.b}-N{self.n}-K{self.k}"

    @property
    def weight_bytes(self):
        return 9 * self.n * self.k // 32

    @property
    def input_bytes(self):
        return self.weight_bytes + 2 * self.b * self.k

    @property
    def flops(self):
        return 2 * self.b * self.n * self.k


def performance_cases():
    return [Case(b, n, k) for n, k in SHAPES for b in (1, 2, 4)]


def quick_cases():
    return [
        Case(3, 48, 96, "wrap"),
        Case(1, 4112, 4128, "pairs"),
        Case(2, 1024, 4096, "onehot"),
        Case(1, 4096, 4096),
        Case(4, 28672, 8192),
    ]


def scale(c):
    e, m = divmod(c, 8)
    return m * 2.0**-17 if not e else (8 + m) * 2.0 ** (e - 18)


@cache
def scale_distribution(device):
    # Empirical quantiles of group maxima, sampled once for inexpensive staging.
    rng = np.random.default_rng(7541)
    w = rng.normal(size=(65536, 32)) * 0.02
    w[rng.random(w.shape) < 0.002] *= 12
    magnitudes = np.abs(w).max(1) * np.exp(rng.normal(0, 0.5, len(w))) / 6
    codes = np.searchsorted([scale(c) for c in range(256)], magnitudes).clip(0, 255)
    return torch.tensor(codes, dtype=torch.uint8, device=device)


def random_inputs(case, rng, device):
    b, n, k = case.dims
    opts = {"generator": rng, "device": device}
    x = torch.randn((b, k), **opts)
    x *= 1 + 19 * (torch.rand((1, k), **opts) < 0.01)
    x = x.sign() * x.abs().clamp(2**-24, 2**16)
    w = torch.randint(256, (n // 16, k // 16, 64), dtype=torch.uint8, **opts)
    s = scale_distribution(device)[
        torch.randint(65536, (n, k // 32), dtype=torch.int32, **opts)
    ]
    return x.bfloat16(), w, s


def scalar_payload(state):
    h = state >> 2

    def parity(mask):
        return (h & mask).bit_count() & 1

    p = parity(0x1089) | parity(0x2112) << 1
    q = parity(0x0A24) | parity(0x2441) << 1
    return PALETTE[p][(state & 3) ^ q]


def scalar_decode(tile, t):
    """Read the 16 stream bits ending at transition t, oldest first."""
    state = 0
    for z in range(2 * t - 14, 2 * t + 2):
        word, bit = divmod(z % 512, 32)
        w = int.from_bytes(tile[4 * word : 4 * word + 4], "little")
        state = 2 * state + ((w >> (31 - bit)) & 1)
    return state, scalar_payload(state)


def states(packed):
    words = packed.view(torch.int32).long() & 0xFFFFFFFF
    pairs = words | (words.roll(1, -1) << 32)
    shifts = torch.arange(30, -1, -2, device=packed.device)
    return (pairs.unsqueeze(-1) >> shifts) & 65535


def payloads(s):
    h = s >> 2

    def parity(mask):
        v = h & mask
        for shift in (8, 4, 2, 1):
            v = v ^ (v >> shift)
        return v & 1

    p = parity(0x1089) + 2 * parity(0x2112)
    q = parity(0xA24) + 2 * parity(0x2441)
    return torch.tensor(PALETTE, device=s.device)[p, (s & 3) ^ q]


def scales_float(c):
    e, m = c.int() >> 3, c.int() & 7
    return torch.ldexp(torch.where(e == 0, m, m + 8).float(), e.clamp_min(1) - 18)


@cache
def _table(device):
    return payloads(torch.arange(65536, device=device))


def decode(w, s):
    values = _table(w.device)[states(w)].transpose(1, 2).reshape(len(s), -1, 32)
    return (values * scales_float(s).unsqueeze(-1)).flatten(1)


def oracle(x, w, s, dtype=torch.float64):
    """Bound memory by decoding at most four million weights at once."""
    x = x.to(dtype)
    step = max(16, (2**22 // x.shape[1]) // 16 * 16)
    sums, absolute = [], []
    for i in range(0, len(s), step):
        weights = decode(w[i // 16 : (i + step) // 16], s[i : i + step])
        products = x[:, None, :] * weights
        sums.append(products.sum(-1))
        absolute.append(products.abs().sum(-1))
    return torch.cat(sums, 1), torch.cat(absolute, 1)


def reference(x, w, s):
    return oracle(x, w, s, torch.float32)[0].bfloat16()


def check(y, expected, k):
    ref, a = expected
    limit = 2**-8 * ref.abs() + 2**-26 * max(k, 16384) * a
    error = (y.double() - ref).abs()
    assert torch.all(error <= limit), f"maximum excess {(error - limit).max().item()}"


def sweep():
    """Cyclic de Bruijn B(4,8), using 249 new transitions per tile."""
    seq = []
    a = [0] * 9

    def visit(t, p):
        if t > 8:
            if 8 % p == 0:
                seq.extend(a[1 : p + 1])
            return
        a[t] = a[t - p]
        visit(t + 1, p)
        for j in range(a[t - p] + 1, 4):
            a[t] = j
            visit(t + 1, t)

    visit(1, 1)
    offsets = 249 * np.arange(264)[:, None] + np.arange(256)
    tr = np.array(seq, dtype=np.uint32)[offsets % 65536].reshape(-1, 16)
    words = (tr << np.arange(30, -1, -2, dtype=np.uint32)).sum(1).astype("<u4")
    return torch.from_numpy(words.view(np.uint8).reshape(132, 2, 64))


PRECISION = ("pairs", "fp16pairs", "groups", "cancel", "aligned", "range")


def correctness_cases(full=False):
    cases = quick_cases() + [
        Case(1, 16, 32, "zero"),
        Case(4, 16, 96, "alternating"),
        Case(2, 48, 64, "range"),
        Case(3, 32, 4128, "groups"),
        Case(4, 4112, 96, "uniform"),
        Case(3, 6144, 4096),
        Case(1, 16, 32768, "aligned"),
        Case(2, 32768, 32, "uniform"),
    ]
    cases.extend(Case(3, 48, 96, p) for p in PRECISION)
    cases.extend(Case(4, 16, 32, str(byte)) for byte in (0, 85, 170, 255))
    if full:
        for case in performance_cases():
            cases.append(case)
            cases.extend(Case(*case.dims, p) for p in PRECISION)
    return list(dict.fromkeys(cases))


def fixture(case, seed, device):
    _b, _n, k = case.dims
    rng = torch.Generator(device=device).manual_seed(seed)
    x, w, s = random_inputs(case, rng, device)
    kind = case.kind
    if kind in ("uniform", "wrap"):
        s.random_(256, generator=rng)
        if kind == "wrap":
            w[..., :60] = 0
        x = torch.exp2(
            torch.empty_like(x, dtype=torch.float32).uniform_(-24, 16, generator=rng)
        ).bfloat16()
    elif kind == "zero":
        x.fill_(65536)
        s.zero_()
    elif kind == "alternating":
        s.fill_(1)
        s[:, 1::2] = 255
    elif kind == "onehot":
        x.zero_()
        x[0, -1] = 1
    elif kind.isdigit():
        w.fill_(int(kind))
        s.fill_(120)
    elif kind in PRECISION:
        w.fill_(255)
        s.fill_(120)
        if kind in ("pairs", "fp16pairs"):
            code, pos, neg = (
                (124, 1.390625, -1.359375)
                if kind == "pairs"
                else (123, 1.4765625, -1.4609375)
            )
            s.fill_(code)
            x[:, ::2], x[:, 1::2] = pos, neg
        elif kind == "groups":
            x.zero_()
            x[:, ::32], x[:, 7::32], x[:, 19::32] = 1, 2**-8, 2**-10
            x[:, 32::64], x[:, 39::64] = -1, -(2**-8)
        elif kind == "range":
            s.fill_(1)
            s[1::2] = 255
            x.fill_(2**-24)
            x[:, ::64] = 65536
            x[:, 1::64] = -65536
        elif kind == "aligned":
            cut, pos, neg, code = (
                (12124, 1.7578125, -1.0234375, 123)
                if k == 32768
                else (k // 2, 1.6328125, -1.5859375, 125)
            )
            s.fill_(code)
            x[:, :cut], x[:, cut:] = pos, neg
        else:
            cut = k // 2 + max(1, k // 2048)
            x[:, :cut], x[:, cut:] = 1, -1
    return x, w, s
