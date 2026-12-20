"""Deterministic trees, numerical fixtures and independent explicit-state oracle."""

import random
from typing import NamedTuple

import torch


class Case(NamedTuple):
    h: int
    n: int
    family: str
    pattern: str = "random"

    @property
    def name(self):
        return f"hv{self.h}-n{self.n}-{self.family}-{self.pattern}"


def performance_cases():
    return [
        Case(h, n, f)
        for h in (32, 48)
        for n in (32, 64)
        for f in ("binary", "trunk8", "trunk16", "forest16")
    ]


def quick_cases():
    return [performance_cases()[0], performance_cases()[-2]]


def correctness_cases(full=False):
    return list(_cases(full))


def _cases(full):
    for h in (16, 32, 48):
        for n in (8, 16, 32, 64):
            for f in (
                "binary",
                "trunk8",
                "trunk16",
                "forest16",
                "roots",
                "star",
                "random",
            ):
                yield Case(h, n, f)
            yield Case(h, n, "chain3", "ancestor")
            if full or (h, n) in [(16, 8), (48, 64)]:
                for pattern in (
                    "reset",
                    "zero_q",
                    "zero_sv",
                    "residual",
                    "small",
                    "state",
                    "repeat",
                    "boundary",
                    "alternating",
                    "cancel",
                    "mixed",
                    "midpoint",
                    "reconstruct",
                    "edges",
                ):
                    yield Case(h, n, "forest16", pattern)


def parents(n, f, seed):
    if f == "chain3":
        return [-1, 0, 1] + [-1] * (n - 3)
    rng = random.Random(seed)
    p = []
    depth = []
    for i in range(n):
        if not i or f == "roots":
            a = -1
        elif f == "binary":
            a = (i - 1) // 2
        elif f.startswith("trunk"):
            a = min(i - 1, int(f[5:]) - 2)
        elif f == "star":
            a = 0
        elif f == "forest16":
            a = i - 1 if i % 16 else -1
        elif f == "random":
            a = rng.choice([-1] + [j for j, d in enumerate(depth) if d < 16])
        else:
            raise ValueError(f)
        p.append(a)
        depth.append(1 if a < 0 else depth[a] + 1)
    # Assign fresh node labels in a randomized topological order.
    labels = {-1: -1}
    out = []
    for i in range(n):
        node = rng.choice(
            [j for j, a in enumerate(p) if a in labels and j not in labels]
        )
        out.append(labels[p[node]])
        labels[node] = i
    return out


def inputs(case, seed=100, device="cpu"):
    h, n, f, pattern = case
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand(*dims):
        return torch.rand(*dims, generator=gen, device=device)

    def vector(scale):
        x = torch.randn(1, 16, n, 128, generator=gen, device=device)
        return (x * (scale / x.norm(dim=-1, keepdim=True))).bfloat16()

    p = torch.tensor(parents(n, f, seed), dtype=torch.int32, device=device)
    s = rand(1, h, 128, 128) * 0.5 - 0.25
    q, k = vector(128**-0.5), vector(1.0)
    v = (rand(1, h, n, 128) * 2 - 1).bfloat16()
    a, b = 0.8 + 0.2 * rand(1, h, n), rand(1, h, n)
    if pattern == "reset":
        a.fill_(0.9)
        a[..., ::3] = 0
        b.fill_(1)
    elif pattern == "ancestor":
        # The root and grandchild write orthogonal keys. Their projected
        # contributions cancel only with an accurate two-edge decay.
        for t in (s, q, k, v, b):
            t.zero_()
        a.fill_(1)
        a[:, :, 1:3] = 0.9
        k[:, :, 0, 0] = 1
        k[:, :, 2, 1] = 1
        q[:, :, 2, :2] = 0.5
        v[:, :, 0] = 1
        v[:, :, 2] = -1
        b[:, :, 0] = 1
        b[:, :, 2] = a[:, :, 1] * a[:, :, 2]
    elif pattern == "zero_q":
        q.zero_()
    elif pattern == "zero_sv":
        s.zero_()
        v.zero_()
    elif pattern == "edges":
        for t in (a, b):
            t[..., ::2] = 2**-149
            t[..., 1::2] = 1 - 2**-24
    elif pattern == "small":
        q.fill_(2**-26)
        k[..., 1:] = 2**-25
        s.fill_(1)
        a.fill_(1)
        b.zero_()
    elif pattern == "mixed":
        s[..., ::2, :] *= 2**-20
        q.mul_(10)
    elif pattern in ("state", "reconstruct", "midpoint"):
        a.fill_(1)
        b.zero_()
        q.zero_()
        if pattern == "midpoint":
            q[..., 0] = 1
            s.fill_(0.5 + 2**-9)
            s[..., ::2] += 2**-24
            s[..., 1::2] -= 2**-24
        else:
            q[..., ::2] = 0.087890625
            q[..., 1::2] = -0.087890625
            s[..., ::2, :] = 1
            s[..., 1::2, :] = 1 - (2**-12 if pattern == "state" else 2**-10 + 2**-18)
    elif pattern == "residual":
        k.zero_()
        k[..., 0] = 1
        q.copy_(k)
        a.fill_(1)
        b.fill_(1 - 2**-16)
        v.zero_()
    elif pattern in ("repeat", "boundary", "alternating", "cancel"):
        a.fill_(1)
        b.fill_(0.875)
        c = 0.08837890625
        k.fill_(c)
        q.copy_(k)
        if pattern == "boundary":
            k.fill_(0.0888671875)
            b.fill_(1)
        if pattern == "alternating":
            v.fill_(1)
            v[:, :, ::2] = -1
        if pattern == "cancel":
            s.fill_(0.125)
            v.fill_(
                -(1 - 0.875 * 128 * c * c) * 128 * c * 0.125 / (0.875 * 128 * c * c)
            )
    elif pattern != "random":
        raise ValueError(pattern)
    return s, p, q, k, v, a, b


def oracle(args, trace=False):
    s, p, q, k, v, a, b = args
    parent = p.tolist()
    s = s[0].double()
    group = len(s) // 16
    q, k = [t[0].double().repeat_interleave(group, 0) for t in (q, k)]
    v, a, b = [t[0].double() for t in (v, a, b)]
    states = []
    outputs = []
    updates = []
    for i, j in enumerate(parent):
        prev = s if j < 0 else states[j]
        key = k[:, i, :, None]
        pred = (key.mT @ prev).squeeze(1)
        alpha = a[:, i, None]
        u = b[:, i, None] * (v[:, i] - alpha * pred)
        state = torch.baddbmm(prev * alpha[:, :, None], key, u[:, None, :])
        states.append(state)
        updates.append(u)
        outputs.append((q[:, i, None, :] @ state).squeeze(1))
    y = torch.stack(outputs, 1)[None]
    if trace:
        return y, torch.stack(updates, 1)
    return y


def errors(y, r):
    diff = (y.double() - r).abs()
    ratio = diff / (2**-14 + (2**-8 + 2**-16) * r.abs())
    bad = (ratio > 1) | ~ratio.isfinite()
    peak, i = ratio.flatten().max(0)
    absolute, rho, index, count = torch.stack([diff.max(), peak, i, bad.sum()]).tolist()
    index = int(index)
    coords = []
    for d in reversed(r.shape):
        coords.insert(0, index % d)
        index //= d
    return {"max_abs": absolute, "rho": rho, "worst": coords, "failures": int(count)}


class NumericalError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"Output failed FP64 comparison: {report}")


def check(y, r):
    if not (
        y.dtype == torch.bfloat16
        and y.shape == r.shape
        and y.device == r.device
        and y.is_contiguous()
    ):
        raise ValueError(
            "Expected a contiguous BF16 output matching reference shape and device"
        )
    report = errors(y, r)
    if report["failures"]:
        raise NumericalError(report)
    return report


def profile_call(call, device, mode, n):
    """Measure a warmed eager allocation peak and capture only the operator."""
    import ctypes as ct

    from . import _extension

    with torch.cuda.device(device):
        call()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        y = call()
        scratch = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
        if scratch > 16 * 1024**2:
            raise RuntimeError(f"Workspace exceeds 16 MiB: {scratch} bytes")
        del y
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            output = call()
        count = ct.c_size_t()
        runtime = ct.CDLL("libcudart.so.13")
        status = runtime.cudaGraphGetNodes(
            ct.c_void_p(graph.raw_cuda_graph()), None, ct.byref(count)
        )
        if status or count.value != (2, 4, 2, 2, 2, 1)[mode]:
            raise RuntimeError(f"unexpected graph nodes {count.value}, status {status}")
        graph.instantiate()
        kernels = _extension().resources(mode, n)
        if len(kernels) != count.value or any(k["blocks_per_sm"] < 1 for k in kernels):
            raise RuntimeError(f"Invalid kernel resource report: {kernels}")
        # Keep the final kernel fields for existing JSON consumers.
        summary = {
            key: kernels[-1][key]
            for key in ("registers", "shared_bytes", "local_bytes", "blocks_per_sm")
        }
        return (
            graph,
            output,
            {
                **summary,
                "launches": count.value,
                "workspace_bytes": scratch,
                "kernels": kernels,
            },
        )
