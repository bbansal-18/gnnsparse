import numpy as np
import pytest
import torch
from reference import DT, from_coo, rand_csr, randn, to_t

from gnnsparse.ops import spmm


@pytest.fixture(autouse=True)
def _every_dtype(value_dtype):
    """Run every test in this file in float32 and float64."""


def oracle(A, Xnp):
    return A.to_dense().cpu().numpy().astype(np.float64) @ Xnp.astype(np.float64)


def run(A, Xnp):
    return spmm(A, to_t(Xnp, A.device)).cpu().numpy()


FS = [1, 3, 32, 64, 65]


@pytest.mark.parametrize("F", FS)
@pytest.mark.parametrize("shape,nnz", [((8, 8), 20), ((50, 40), 400), ((40, 50), 400), ((1, 1), 1)])
def test_matches_dense_oracle(dev, shape, nnz, F):
    rng = np.random.default_rng(0)
    A = rand_csr(rng, *shape, nnz, dev)
    X = randn(rng, shape[1], F)
    np.testing.assert_allclose(run(A, X), oracle(A, X), **DT.tol)


def test_identity(dev):
    n = 17
    eye = from_coo(np.arange(n), np.arange(n), np.ones(n), (n, n), dev)
    X = randn(np.random.default_rng(1), n, 5)
    np.testing.assert_allclose(run(eye, X), X, rtol=8 * DT.info.eps)


def test_empty_rows_are_zero(dev):
    A = from_coo([3], [1], [2.0], (6, 4), dev)
    X = randn(np.random.default_rng(2), 4, 3)
    got = run(A, X)
    assert np.all(got[[0, 1, 2, 4, 5]] == 0)
    np.testing.assert_allclose(got[3], 2.0 * X[1], rtol=8 * DT.info.eps)


def test_nnz_zero(dev):
    A = from_coo([], [], [], (4, 5), dev)
    got = run(A, np.ones((5, 3), DT.np))
    assert got.shape == (4, 3) and np.all(got == 0)


def test_zero_rows(dev):
    A = from_coo([], [], [], (0, 5), dev)
    assert run(A, np.ones((5, 3), DT.np)).shape == (0, 3)


@pytest.mark.parametrize("F", [1, 33, 64])
def test_single_dense_row(dev, F):
    rng = np.random.default_rng(3)
    n_cols = 2000
    A = from_coo(
        np.full(n_cols, 2), np.arange(n_cols), rng.standard_normal(n_cols), (5, n_cols), dev
    )
    X = randn(rng, n_cols, F)
    np.testing.assert_allclose(run(A, X), oracle(A, X), **DT.tol)


def test_power_law_graph(dev):
    rng = np.random.default_rng(4)
    n = 500
    deg = np.minimum((rng.pareto(1.2, n) + 1).astype(int), n)  # heavy-tailed degrees
    row = np.repeat(np.arange(n), deg)
    col = rng.integers(0, n, row.size)
    A = from_coo(row, col, rng.standard_normal(row.size), (n, n), dev)
    X = randn(rng, n, 16)
    np.testing.assert_allclose(run(A, X), oracle(A, X), **DT.tol)


def test_out_is_overwritten_and_returned(dev):
    rng = np.random.default_rng(5)
    A = rand_csr(rng, 12, 9, 30, dev)
    X = randn(rng, 9, 4)
    out = to_t(np.full((12, 4), np.nan, dtype=DT.np), dev)
    ret = spmm(A, to_t(X, dev), out=out)
    assert ret is out
    np.testing.assert_allclose(out.cpu().numpy(), oracle(A, X), **DT.tol)


def test_out_nnz_zero_is_zeroed(dev):
    A = from_coo([], [], [], (3, 3), dev)
    out = to_t(np.full((3, 2), 7.0, dtype=DT.np), dev)
    spmm(A, to_t(np.ones((3, 2), DT.np), dev), out=out)
    assert np.all(out.cpu().numpy() == 0)


def test_input_validation(dev):
    rng = np.random.default_rng(6)
    A = rand_csr(rng, 6, 6, 15, dev)
    X = to_t(randn(rng, 6, 3), dev)
    with pytest.raises(ValueError):  # wrong inner dim
        spmm(A, to_t(np.ones((5, 3), DT.np), dev))
    with pytest.raises(ValueError):  # 1-D X
        spmm(A, to_t(np.ones(6, DT.np), dev))
    with pytest.raises(ValueError):  # wrong out shape
        spmm(A, X, out=torch.empty((7, 3), device=dev, dtype=DT.torch))
    with pytest.raises(ValueError):  # out aliases X
        spmm(A, X, out=X)
    with pytest.raises(TypeError):
        spmm(A, np.ones((6, 3), DT.np))
    with pytest.raises(TypeError):
        spmm("not a matrix", X)


def test_device_mismatch(dev, other_dev):
    A = from_coo([0], [0], [1.0], (2, 2), dev)
    X = to_t(np.ones((2, 2)), other_dev)
    with pytest.raises(ValueError):
        spmm(A, X)


def test_non_compact_input(dev):
    rng = np.random.default_rng(7)
    A = rand_csr(rng, 10, 12, 40, dev)
    Xnp = randn(rng, 12, 5)
    Xt = to_t(np.ascontiguousarray(Xnp.T), dev).permute(1, 0)  # (12, 5), strided
    assert not Xt.is_contiguous()
    np.testing.assert_allclose(spmm(A, Xt).cpu().numpy(), oracle(A, Xnp), **DT.tol)


@pytest.mark.parametrize("shape", [(30, 30), (20, 35), (35, 20)])
def test_adjoint_identity_uses_transpose(dev, shape):
    """<A X, Y> == <X, A^T Y>: the identity the backward pass relies on."""
    rng = np.random.default_rng(8)
    A = rand_csr(rng, *shape, 200, dev)
    X = randn(rng, shape[1], 4)
    Y = randn(rng, shape[0], 4)
    lhs = np.vdot(run(A, X).astype(np.float64), Y.astype(np.float64))
    rhs = np.vdot(X.astype(np.float64), run(A.T, Y).astype(np.float64))
    np.testing.assert_allclose(lhs, rhs, **DT.tol)


def test_repeat_is_deterministic(dev):
    rng = np.random.default_rng(9)
    A = rand_csr(rng, 60, 60, 600, dev)
    X = randn(rng, 60, 8)
    np.testing.assert_array_equal(run(A, X), run(A, X))
