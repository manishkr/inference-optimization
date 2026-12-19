"""Reproducible BF16 inputs, performance grid and an independent FP64 oracle."""
from dataclasses import dataclass, replace
import math

import torch

HEADS = ((8, 2), (16, 4), (24, 4))
BRANCHES = (1, 2, 3, 5, 8, 16, 17, 48, 64)
PREFIX = (1, 2, 15, 16, 17, 63, 64, 65, 255, 256, 257, 384, 1000, 2048, 4097, 6144, 16383, 16384)
QUESTIONS = (1, 2, 7, 16, 33, 48, 64, 96, 192, 255, 256)
WORKLOADS = {"quality": (6144, 16, 96), "multirc": (384, 48, 48),
             "onestate": (2048, 64, 96), "agent": (16384, 8, 64)}
PATTERNS = ("random", "sharp", "sink", "dominant", "future", "offset", "uniform",
            "repeat", "identical", "branches", "heads", "heavy", "deep", "tiny",
            "underflow", "score_mid", "value_mid", "weight_fp8", "weight_bf16")


@dataclass(frozen=True)
class Case:
    b: int
    r: int
    p: int
    s: int
    hq: int
    hkv: int
    pattern: str = "random"
    workload: str = ""

    @property
    def name(self):
        return (f"{self.workload or self.pattern}-b{self.b}-r{self.r}-p{self.p}"
                f"-s{self.s}-h{self.hq}x{self.hkv}"
                + (f"-{self.pattern}" if self.workload and self.pattern != "random" else ""))

    @property
    def dims(self):
        return self.b, self.r, self.p, self.s, self.hq, self.hkv

    @property
    def shapes(self):
        b, r, p, s, h, k = self.dims
        return [(b, r, s, h, 256)] + [(b, k, p, 256)] * 2 + [(b, r, k, s, 256)] * 2

    @property
    def input_bytes(self):
        return 2 * sum(math.prod(shape) for shape in self.shapes)

    @property
    def flops(self):
        return 4 * 256 * self.b * self.r * self.hq * (self.s*self.p + self.s*(self.s+1)//2)


# 132 rows per branch and KV head give two 128-row tiles, including a short
# final tile. The 272 blocks fill even a 132-SM GPU without splitting the prefix.
WIDE_TILE_CASE = Case(2, 17, 193, 33, 16, 4)


def performance_cases():
    return [Case(b, r, p, s, h, k, workload=name)
            for name, (p, r, s) in WORKLOADS.items() for h, k in HEADS for b in (1, 8)]


def quick_cases():
    return [Case(1, 3, 17, 7, 24, 4), Case(2, 5, 257, 33, 8, 2, "branches"),
            Case(1, 16, 384, 48, 16, 4, "score_mid"),
            Case(1, 64, 2048, 96, 16, 4, "sink", "onestate"),
            Case(1, 8, 16384, 64, 24, 4, "random", "agent")]


def correctness_cases(full=False):
    cases = [Case(1, 1, p, 1 + i % 2, *HEADS[i % 3]) for i, p in enumerate(PREFIX)]
    cases += [Case(1, 1, 19, s, *HEADS[i % 3], "sharp") for i, s in enumerate(QUESTIONS)]
    cases += [Case(1, r, 31, 7, h, k, "branches") for h, k in HEADS for r in BRANCHES]
    cases += [Case(1, 2, 131, 17, 24, 4, pattern) for pattern in PATTERNS]
    cases += [Case(8, 2, 67, 9, 8, 2), Case(3, 3, 97, 5, 16, 4, "heads"),
              Case(1, 1, 2, 1, 8, 2, "underflow"), WIDE_TILE_CASE, *quick_cases()[:3]]
    if full:
        cases += [replace(c, pattern=pattern) for c in performance_cases() for pattern in PATTERNS]
    return cases


def random_inputs(case, generator, device):
    # Truncation gives a deterministic upper bound on every absolute dot product.
    return tuple(torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
                 .clamp_(-4, 4) for shape in case.shapes)


def validate_inputs(xs):
    """Certify all visible absolute products via the infinity norm of Q and L1 of K."""
    q, sk, sv, bk, bv = xs
    maxima = torch.stack([x.abs().amax().double() for x in xs])
    key_norm = max(k.abs().sum(-1, dtype=torch.float64).amax() for k in (sk, bk))
    limits = maxima.new_tensor([64, 64, 1024, 64, 1024])
    if not ((maxima <= limits).all() & (maxima[0] * key_norm <= 65536)):
        raise ValueError("fixture violates a finite, magnitude or absolute dot product bound")


def make_inputs(case, seed=1234, device="cpu"):
    rng = torch.Generator(device=device).manual_seed(seed)
    q, sk, sv, bk, bv = xs = random_inputs(case, rng, device)
    kind = case.pattern
    if kind == "sharp":
        sk.mul_(4)
        bk.mul_(4)
    elif kind == "uniform":
        q.zero_()
    elif kind == "repeat":
        for prefix, branch in ((sk, bk), (sv, bv)):
            row = prefix[:, :, :1].clone()
            prefix.copy_(row)
            branch.copy_(row[:, None])
    elif kind == "identical":
        for x in (q, bk, bv):
            x.copy_(x[:, :1].clone())
    elif kind == "heads":
        for value in (sv, bv):
            value.copy_(torch.arange(case.hkv, device=device)[:, None, None] * 16 - 20)
    elif kind in ("sink", "dominant", "future", "branches"):
        q.fill_(1)
        sk.zero_()
        bk.zero_()
        if kind == "sink":
            sk[:, :, case.p // 2] = 4
            sv[:, :, case.p // 2] = 17
        else:
            token = {"dominant": case.s // 2, "future": case.s - 1, "branches": 0}[kind]
            bk[:, :, :, token] = 4
            bv[:, :, :, token] = (torch.arange(case.r, device=device) + 1)[:, None, None] * 8
    elif kind == "offset":
        q.fill_(1)
        for k in (sk, bk):
            k.mul_(0.25).add_(18.75)
    elif kind in ("tiny", "value_mid"):
        for v in (sv, bv):
            if kind == "tiny":
                v.mul_(2.0**-100)
            else:
                v.fill_(1 + 2**-4 + 2**-6)
    elif kind == "score_mid":
        q.fill_(1)
        for k, v in ((sk, sv), (bk, bv)):
            k.fill_(16)
            k[..., ::2, -2:] = k.new_tensor([34, 2**-6])
            k[..., 1::2, -2:] = k.new_tensor([38, -2**-6])
            v[..., ::2, :] = 1
            v[..., 1::2, :] = -1
    elif kind in ("weight_fp8", "weight_bf16", "deep", "heavy", "underflow"):
        q.zero_()
        q[..., :3] = 16
        for k, v in ((sk, sv), (bk, bv)):
            pos = torch.arange(k.size(-2), device=device)
            peak = pos % (128 if kind == "heavy" else 64) == 0
            k.zero_()
            if kind == "underflow":
                k[..., :2] = (~peak)[:, None] * -46.5
                v.copy_((~peak)[:, None] * 1024)
                continue
            if kind.startswith("weight"):
                a, b = ((0.5332, 0.5918) if kind == "weight_fp8" else
                        (0.5 + 2**-9 + 2**-13, 0.5 + 3*2**-9 - 2**-13))
                score = torch.where(pos % 2 == 1, math.log(a), math.log(b))
                val = torch.where(pos % 2 == 1, 1., -1.)
            else:
                score = torch.full_like(pos, -(12.05 if kind == "heavy" else 25.5) * math.log(2),
                                        dtype=torch.float32)
                val = torch.ones_like(score)
            score[peak] = 0
            val[peak] = -1 if kind == "heavy" else 0
            v.copy_(val[:, None])
            # Three BF16 components put a log weight just across a rounding midpoint.
            for i in range(3):
                part = score.bfloat16()
                k[..., i] = part
                score -= part.float()
    elif kind != "random":
        raise ValueError(kind)
    validate_inputs(xs)
    return xs


def sample_rows(case, seed=1):
    """Flat physical row indices on CPU. Include every required boundary before sampling."""
    b, r, _, s, h, _ = case.dims
    n = b*r*s*h
    if n <= 65536:
        return torch.arange(n)
    boundaries = torch.tensor(sorted({0, s//2, s-1}))
    tokens = torch.arange(b*r)[:, None] * s + boundaries
    fixed = (tokens.flatten()[:, None] * h + torch.arange(h)).flatten()
    extra = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:8192]
    return torch.unique(torch.cat([fixed, extra]))


def oracle(xs, rows=None, row_chunk=128, token_chunk=256):
    """Return FP64 reference and bound [selected rows, 256], in requested order.

    The prefix is shared within each batch/KV group. Only private tokens need
    gathering by branch. Both passes have bounded row and token working sets.
    """
    q, sk, sv, bk, bv = xs
    b, r, s, h, d = q.shape
    k, p = sk.shape[1:3]
    device = q.device
    if rows is None:
        rows = torch.arange(b*r*s*h)
    rows = rows.cpu()
    groups = (rows // (r*s*h)) * k + rows % h // (h//k)
    out = torch.empty((len(rows), d), dtype=torch.float64, device=device)
    tolerance = torch.empty_like(out)
    for group in groups.unique().tolist():
        batch, kv = divmod(group, k)
        positions = torch.where(groups == group)[0]
        for pos in positions.split(row_chunk):
            ids = rows[pos].to(device)
            branch = ids // (s*h) % r
            t = ids // h % s
            query = q.view(-1, d)[ids].double()

            def tiles():
                for start in range(0, p, token_chunk):
                    sl = slice(start, start+token_chunk)
                    yield sk[batch, kv, sl].double(), sv[batch, kv, sl].double(), None
                for start in range(0, s, token_chunk):
                    sl = slice(start, start+token_chunk)
                    mask = torch.arange(start, min(start+token_chunk, s), device=device) <= t[:, None]
                    yield bk[batch, branch, kv, sl].double(), bv[batch, branch, kv, sl].double(), mask

            def scores(keys, mask):
                if mask is None:
                    return (query @ keys.T) / 16
                return ((query[:, None] * keys).sum(-1) / 16).masked_fill(~mask, -torch.inf)

            maximum = query.new_full((len(pos), 1), -torch.inf)
            total = torch.zeros_like(maximum)
            numerator = torch.zeros_like(query)
            weighted = torch.zeros_like(query)
            absolute = torch.zeros_like(query)
            for keys, values, mask in tiles():
                logits = scores(keys, mask)
                new = torch.maximum(maximum, logits.amax(-1, keepdim=True))
                correction = (maximum - new).exp()
                w = (logits - new).exp()
                total = total * correction + w.sum(-1, keepdim=True)
                numerator *= correction
                weighted *= correction
                if mask is None:
                    numerator += w @ values
                    weighted += w @ values.abs()
                    absolute += values.abs().sum(0)
                else:
                    numerator += torch.bmm(w[:, None], values).squeeze(1)
                    weighted += torch.bmm(w[:, None], values.abs()).squeeze(1)
                    absolute += (mask[..., None] * values.abs()).sum(1)
                maximum = new

            ref = numerator / total
            weighted /= total
            dn = torch.zeros_like(query)
            for keys, values, mask in tiles():
                prob = (scores(keys, mask) - maximum).exp() / total
                ms = (query.abs() @ keys.abs().T if mask is None
                      else (query.abs()[:, None] * keys.abs()).sum(-1))
                diff = (values - ref[:, None]).abs_()
                dn += torch.bmm((prob * (1 + ms / 16))[:, None], diff).squeeze(1)
            u = 2.0**-126 * (absolute + (p + t[:, None] + 2))
            where = pos.to(device)
            out[where] = ref
            tolerance[where] = u + 2.0**-7 * (ref.abs() + weighted) + 2.0**-14 * dn
    return out, tolerance


def check_output(out, rows, expected):
    ref, bound = expected
    got = out.reshape(-1, 256)[rows.to(out.device)].double()
    ratio = (got - ref).abs() / bound
    worst = ratio.nan_to_num(nan=math.inf, posinf=math.inf).argmax().item()
    i, d = divmod(worst, 256)
    value = ratio[i, d].item()
    if not value <= 1:
        coords = tuple(int(x) for x in torch.unravel_index(rows[i], out.shape[:-1]))
        raise AssertionError(f"error/bound={value:.7g} at {coords + (d,)}, "
                             f"got {got[i,d].item()}, ref {ref[i,d].item()}, bound {bound[i,d].item()}")
    return value
