from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build  # noqa: E402
import forkattention as fa  # noqa: E402
from forkattention.testing import correctness_cases  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true", help="All fixtures at every timed shape, two seeds")
    parser.addoption("--require-cuda", action="store_true", help="Fail when CUDA is unavailable")


def pytest_configure(config):
    if config.getoption("--require-cuda") or config.getoption("--full"):
        if not torch.cuda.is_available():
            raise pytest.UsageError("GPU validation requires a visible CUDA device. "
                                    "Check the driver and CUDA_VISIBLE_DEVICES, or use --cpu.")


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        full = metafunc.config.getoption("--full")
        metafunc.parametrize("case", correctness_cases(full), ids=lambda c: c.name)
        metafunc.parametrize("seed", [100, 2026] if full else [100])


@pytest.fixture(scope="session")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    build.build()
    return fa.best_device()


@pytest.fixture(scope="session")
def backends(device):
    names = fa.available_backends(device)
    assert names, "No compatible compiled backend"
    return names


@pytest.fixture(params=["portable", "starter", "fast"])
def backend(request, backends):
    if request.param not in backends:
        pytest.skip(f"{request.param} unavailable on this GPU")
    return request.param
