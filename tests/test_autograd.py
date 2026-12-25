"""Gradient rules: finite differences, PyTorch's own sparse ops, and dense algebra."""

import numpy as np
import pytest
import torch
from reference import power_law_csr
from torch.autograd import gradcheck, gradgradcheck

from gnnsparse import CSRMatrix, gather, scatter_add, spmm

F64 = torch.float64


def rand64(*shape, dev="cpu", grad=True):
    return torch.randn(*shape, dtype=F64, device=dev, requires_grad=grad)


@pytest.fixture
def A(dev):
    """Non-symmetric and non-square, with an empty row and an empty column."""
    rng = np.random.default_rng(0)
    D = np.where(rng.random((7, 5)) < 0.45, rng.standard_normal((7, 5)), 0.0)
    D[3], D[:, 1] = 0.0, 0.0
    return CSRMatrix.from_dense(D, dev, dtype=F64)


@pytest.fixture
def idx(dev):
    return torch.tensor([4, 0, 0, 2, 4, 1], device=dev)  # repeats 0 and 4, never 3


# ------------------------------------------------------------------ finite differences
def test_gradcheck_all_ops(dev, A, idx):
    X, S = rand64(5, 3, dev=dev), rand64(6, 3, dev=dev)
    nondet = 1e-12 if dev.type == "cuda" else 0.0  # atomics add in no fixed order
    for check in (gradcheck, gradgradcheck):
        assert check(lambda x: spmm(A, x), (X,))
        assert check(lambda x: gather(x, idx), (X,), nondet_tol=nondet)
        assert check(lambda s: scatter_add(s, idx, 5), (S,), nondet_tol=nondet)


def test_gradgradcheck_through_a_nonlinearity(dev, A, idx):
    """The ops are linear, so only a composition has a nonzero second derivative."""

    def f(x):
        return scatter_add(gather(spmm(A, x.sin()).tanh(), idx) ** 2, idx, 5)

    X = rand64(5, 2, dev=dev)
    assert gradcheck(f, (X,), nondet_tol=1e-12)
    assert gradgradcheck(f, (X,), nondet_tol=1e-12)


# ------------------------------------------------------------------ independent oracles
def test_spmm_gradient_is_dense_transpose_product(dev, A):
    X, W = rand64(5, 3, dev=dev), rand64(7, 3, dev=dev, grad=False)
    (spmm(A, X) * W).sum().backward()
    torch.testing.assert_close(X.grad, A.to_dense().T @ W)


@pytest.mark.parametrize("dt", [torch.float32, F64])
def test_gradients_match_torch_sparse_ops(dev, dt):
    rng = np.random.default_rng(1)
    A = power_law_csr(rng, 400, dev).to(dtype=dt)
    S = torch.sparse_csr_tensor(A.indptr, A.indices, A.values, A.shape)
    idx = torch.tensor(np.minimum(rng.zipf(1.5, 900) - 1, 399), device=dev)

    def ours(x):
        return scatter_add(gather(spmm(A, x), idx).tanh(), idx, 400)

    def theirs(x):
        picked = torch.sparse.mm(S, x).index_select(0, idx).tanh()
        return torch.zeros_like(x).index_add_(0, idx, picked)

    x1 = torch.randn(400, 17, dtype=dt, device=dev, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_()
    W = torch.randn(400, 17, dtype=dt, device=dev)
    y1, y2 = ours(x1), theirs(x2)
    (y1 * W).sum().backward()
    (y2 * W).sum().backward()
    tol = dict(rtol=1e4 * torch.finfo(dt).eps, atol=1e4 * torch.finfo(dt).eps)
    torch.testing.assert_close(y1, y2, **tol)
    torch.testing.assert_close(x1.grad, x2.grad, **tol)


# ------------------------------------------------------------------ autograd behavior
def test_repeated_indices_accumulate(dev):
    X = torch.zeros(3, 2, device=dev, requires_grad=True)
    gather(X, torch.tensor([1, 1, 1, 0], device=dev)).sum().backward()
    assert X.grad.tolist() == [[1, 1], [3, 3], [0, 0]]


def test_output_tracks_grad_only_when_input_does(dev, A):
    X = rand64(5, 3, dev=dev)
    assert spmm(A, X).requires_grad
    assert not spmm(A, X.detach()).requires_grad
    with torch.no_grad():
        assert not spmm(A, X).requires_grad


def test_non_contiguous_input_gradient(dev, A):
    X = rand64(3, 5, dev=dev)
    spmm(A, X.t()).sum().backward()
    want = A.to_dense().sum(0).expand(3, 5)
    torch.testing.assert_close(X.grad, want)


def test_modifying_idx_before_backward_raises(dev):
    """Otherwise backward would scatter into the wrong rows, or out of bounds."""
    X = torch.ones(3, 2, device=dev, requires_grad=True)
    for op in (lambda i: gather(X, i), lambda i: scatter_add(X, i, 3)):
        idx = torch.tensor([0, 1, 2], device=dev)
        y = op(idx)
        idx[0] = 2
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y.sum().backward()


def test_argument_errors_are_unchanged_through_autograd(dev, A, idx):
    X = rand64(5, 3, dev=dev)
    with pytest.raises(TypeError):
        spmm(A, np.ones((5, 3)))
    with pytest.raises(TypeError):
        spmm(A, X.float())
    with pytest.raises(ValueError):
        spmm(A, X[:4])
    with pytest.raises(ValueError):
        gather(X, idx + 4)
    with pytest.raises(ValueError):
        scatter_add(rand64(6, 3, dev=dev), idx, 4)


@pytest.mark.parametrize("F,M", [(0, 6), (3, 0)])
def test_empty_shapes_backward(dev, A, F, M):
    X = rand64(5, F, dev=dev)
    idx = torch.zeros(M, dtype=torch.int64, device=dev)
    (spmm(A, X).sum() + gather(X, idx).sum()).backward()
    assert X.grad.shape == (5, F)


def test_torch_func_grad(dev, A):
    X = rand64(5, 3, dev=dev, grad=False)
    got = torch.func.grad(lambda x: (spmm(A, x) ** 2).sum())(X)
    D = A.to_dense()
    torch.testing.assert_close(got, 2 * D.T @ (D @ X))
