"""Build-level checks and the public functional API."""

import pytest
import torch

import gnnsparse
from gnnsparse import _C, CSRMatrix, ops


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_extension_runs_on_as_many_threads_as_pytorch(threads):
    """at::parallel_for silently becomes a serial loop if the build lacks OpenMP."""
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        assert _C.parallel_threads() == threads
    finally:
        torch.set_num_threads(before)


def test_functional_api_matches_raw_ops(dev):
    A = CSRMatrix.from_coo([0, 1, 1], [1, 0, 2], [1.0, 2.0, 3.0], (2, 3), dev)
    X, idx = torch.randn(3, 4, device=dev), torch.tensor([2, 0, 2], device=dev)
    assert torch.equal(gnnsparse.spmm(A, X), ops.spmm(A, X))
    assert torch.equal(gnnsparse.gather(X, idx), ops.gather(X, idx))
    assert torch.equal(gnnsparse.scatter_add(X, idx, 5), ops.scatter_add(X, idx, 5))


def test_functional_api_has_no_out_argument(dev):
    X = torch.ones(2, 2, device=dev)
    with pytest.raises(TypeError):
        gnnsparse.gather(X, torch.tensor([0], device=dev), out=X)


def test_direct_kernel_calls_check_shapes_and_dtypes():
    """The compiled layer must not read out of bounds if a caller skips gnnsparse.ops."""
    ip, ix, v = torch.tensor([0, 1]), torch.tensor([0]), torch.ones(1)
    X = torch.ones(1, 2)
    assert torch.equal(_C.spmm(ip, ix, v, X), X)
    bad_calls = [
        (torch.tensor([0, 5]), ix, v, X),  # indptr runs past nnz
        (ip, ix.int(), v, X),  # mixed index dtypes
        (ip, ix, v.double(), X),  # mixed value dtypes
        (ip, ix, v, torch.ones(4, 2).t()),  # not contiguous
        (ip, ix, v, X, torch.ones(3, 2)),  # wrong out shape
    ]
    for args in bad_calls:
        with pytest.raises(RuntimeError):
            _C.spmm(*args)
