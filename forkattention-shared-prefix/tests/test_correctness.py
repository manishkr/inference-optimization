import torch

import forkattention as fa
from forkattention.testing import check_output, make_inputs, oracle, sample_rows


def test_attention(case, seed, backends, device, record_property):
    xs = make_inputs(case, seed, device)
    rows = sample_rows(case, seed)
    expected = oracle(xs, rows)
    for name in backends:
        out = fa.fork_attention(*xs, backend=name)
        assert out.is_contiguous() and out.device == xs[0].device
        assert out.dtype == torch.bfloat16 and out.shape == xs[0].shape
        assert torch.isfinite(out).all()
        ratio = check_output(out, rows, expected)
        record_property(f"{name}_max_error_ratio", ratio)
