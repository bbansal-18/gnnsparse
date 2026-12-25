import numpy as np
import pytest
import reference
import torch

from gnnsparse import _C

HAVE_CUDA = torch.cuda.is_available() and _C.has_cuda
DEVICES = ["cpu"] + (["cuda"] if HAVE_CUDA else [])


def pytest_report_header(config):
    return (
        f"gnnsparse: torch {torch.__version__}, {_C.parallel_threads()} CPU threads, "
        f"CUDA build {_C.has_cuda}, GPU available {torch.cuda.is_available()}"
    )


def pytest_generate_tests(metafunc):
    if "dev" in metafunc.fixturenames:
        params = [pytest.param(d, marks=pytest.mark.cuda if d == "cuda" else ()) for d in DEVICES]
        metafunc.parametrize("dev", params, indirect=True)
    if "value_dtype" in metafunc.fixturenames:
        only32 = metafunc.definition.get_closest_marker("float32_only")
        dtypes = [torch.float32] + ([] if only32 else [torch.float64])
        ids = [str(d).replace("torch.", "") for d in dtypes]
        metafunc.parametrize("value_dtype", dtypes, ids=ids, indirect=True)


def pytest_collection_modifyitems(items):
    if not HAVE_CUDA:
        skip = pytest.mark.skip(reason="needs a GPU and a CUDA build")
        for item in items:
            if item.get_closest_marker("cuda"):
                item.add_marker(skip)


@pytest.fixture
def dev(request):
    """Every device this build has kernels for."""
    device = torch.device(request.param)
    return torch.device("cuda", torch.cuda.current_device()) if device.type == "cuda" else device


@pytest.fixture
def other_dev():
    """A device that differs from every real one; needs no hardware."""
    return torch.device("meta")


@pytest.fixture
def value_dtype(request):
    """Run in float32 and float64. The helpers in reference.py follow this setting."""
    previous = reference.DT.torch
    reference.DT.set(request.param)
    yield request.param
    reference.DT.set(previous)


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)
    torch.manual_seed(0)
