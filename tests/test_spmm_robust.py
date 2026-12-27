"""Adversarial tests for spmm (CSR @ dense), device-agnostic.

Design notes
* Every test runs on each device this build supports, in float32 and float64.
* Oracles are independent of the code under test: a naive float64 loop over STORED
  entries, scipy in float64, or dense numpy.
* Accuracy is judged with the rounding bound described in reference.py.
* Sparse semantics: only stored entries participate, so non-finite values in
  unreferenced rows of X must not leak, while a stored explicit zero times inf/NaN
  does give NaN.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from reference import (
    DT,
    assert_close,
    assert_special_equal,
    from_coo,
    from_dense,
    from_scipy,
    loop_oracle,
    max_row_nnz,
    power_law_csr,
    rand_csr,
    randn,
    scipy_oracle,
    to_t,
    torch_oracle,
)

from gnnsparse import ops
from gnnsparse.ops import spmm

FS = [1, 2, 3, 4, 5, 7, 8, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129]
SEEDS = list(range(5))


@pytest.fixture(autouse=True)
def _every_dtype(value_dtype):
    """Run every test in this file in float32 and float64."""


def run(A, X):
    return spmm(A, to_t(X, A.device)).cpu().cpu().numpy()


def check_against_oracles(A, X, slack=2.0):
    got = run(A, X)
    assert_close(got, *loop_oracle(A, X), slack=slack)
    assert_close(got, *scipy_oracle(A, X), slack=slack)
    _, ap, k = scipy_oracle(A, X)
    assert_close(got, torch_oracle(A, X), ap, k, slack=slack)
    return got


# ============================================================ 1. oracle sweeps
@pytest.mark.parametrize("F", FS)
def test_feature_width_sweep(dev, F):
    """F values around multiples of 4/32/64 matter for vectorized and warp kernels."""
    rng = np.random.default_rng(F)
    A = rand_csr(rng, 33, 35, 150, dev)
    check_against_oracles(A, randn(rng, 35, F))


@pytest.mark.parametrize(
    "n_rows,n_cols",
    [
        (1, 1),
        (1, 9),
        (9, 1),
        (2, 3),
        (31, 33),
        (32, 32),
        (33, 31),
        (63, 65),
        (64, 64),
        (65, 63),
        (127, 129),
        (128, 128),
        (129, 127),
        (1000, 40),
    ],
)
@pytest.mark.parametrize("F", [1, 5, 64])
def test_shape_sweep(dev, n_rows, n_cols, F):
    rng = np.random.default_rng(n_rows * 1000 + n_cols + F)
    A = rand_csr(rng, n_rows, n_cols, max(1, n_rows * n_cols // 10), dev)
    check_against_oracles(A, randn(rng, n_cols, F))


@pytest.mark.parametrize("density", ["single_entry", 0.01, 0.1, 0.5, 1.0])
def test_density_sweep(dev, density):
    rng = np.random.default_rng(7)
    n_rows, n_cols = 40, 50
    D = np.zeros((n_rows, n_cols), np.float32)
    if density == "single_entry":
        D[17, 23] = 1.5
    else:
        D = np.where(rng.random((n_rows, n_cols)) < density, randn(rng, n_rows, n_cols), 0.0)
        D = D.astype(np.float32)
    A = from_dense(D, dev)
    check_against_oracles(A, randn(rng, n_cols, 8))


# ============================================================ 2. structured matrices
def structured_cases():
    rng = np.random.default_rng(100)
    n = 24

    def dense(shape=(n, n), p=0.3):
        return np.where(rng.random(shape) < p, rng.standard_normal(shape), 0.0).astype(np.float32)

    def zeros():
        return np.zeros((n, n), np.float32)

    cases = {}
    cases["identity"] = np.eye(n, dtype=np.float32)
    cases["diagonal"] = np.diag(rng.standard_normal(n)).astype(np.float32)
    P = zeros()
    P[np.arange(n), rng.permutation(n)] = 1.0
    cases["permutation"] = P
    cases["all_ones"] = np.ones((n, n), np.float32)
    A = zeros()
    A[7] = rng.standard_normal(n)
    cases["single_dense_row"] = A  # degree == n_cols
    A = zeros()
    A[:, 5] = rng.standard_normal(n)
    cases["single_column"] = A
    A = zeros()
    A[3, 19] = 2.5
    cases["single_entry"] = A
    A = dense()
    A[:10] = 0
    cases["leading_empty_rows"] = A
    A = dense()
    A[-10:] = 0
    cases["trailing_empty_rows"] = A
    A = dense()
    A[::2] = 0
    cases["interleaved_empty_rows"] = A
    cases["block_diagonal"] = (
        sp.block_diag([sp.csr_matrix(dense((8, 8), 0.5)) for _ in range(3)])
        .toarray()
        .astype(np.float32)
    )
    cases["banded"] = np.triu(np.tril(dense(p=1.0), 2), -2)
    cases["upper_triangular"] = np.triu(dense(p=0.6))
    cases["lower_triangular"] = np.tril(dense(p=0.6))
    A = dense(p=0.05)
    A[0] = rng.standard_normal(n)
    cases["one_heavy_row"] = A
    cases["tall"] = dense((60, 7), 0.3)
    cases["wide"] = dense((7, 60), 0.3)
    return cases


CASES = structured_cases()


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("F", [1, 5, 33])
def test_structured_matrices(dev, name, F):
    D = CASES[name]
    A = from_dense(D, dev)
    rng = np.random.default_rng(len(name) * 31 + F)
    X = randn(rng, D.shape[1], F)
    got = run(A, X)
    D64, X64 = D.astype(np.float64), X.astype(np.float64)  # oracle straight from dense
    k = int((D != 0).sum(1).max())
    assert_close(got, D64 @ X64, np.abs(D64) @ np.abs(X64), k)
    assert_close(got, *scipy_oracle(A, X))


def test_identity_and_permutation_are_exact(dev):
    rng = np.random.default_rng(3)
    n, F = 24, 9
    X = randn(rng, n, F)
    eye = from_coo(np.arange(n), np.arange(n), np.ones(n), (n, n), dev)
    np.testing.assert_array_equal(run(eye, X), X)
    perm = rng.permutation(n)
    P = from_coo(np.arange(n), perm, np.ones(n), (n, n), dev)
    np.testing.assert_array_equal(run(P, X), X[perm])


def test_extreme_degree_skew(dev):
    rng = np.random.default_rng(5)
    n = 3000
    row = np.concatenate([np.zeros(2900, np.int64), rng.integers(1, n, 3000)])
    col = np.concatenate([np.arange(2900), rng.integers(0, n, 3000)])
    A = from_coo(row, col, randn(rng, row.size), (n, n), dev)
    assert A.row_nnz[0] >= 2900 and np.median(A.row_nnz) <= 2
    check_against_oracles(A, randn(rng, n, 17))


def test_power_law_graph(dev):
    rng = np.random.default_rng(6)
    A = power_law_csr(rng, 600, dev)
    check_against_oracles(A, randn(rng, 600, 16))


def test_many_repeats_are_identical_race_detector(dev):
    """Rows are independent, so any run-to-run difference means a race or uninitialized read."""
    rng = np.random.default_rng(8)
    A = power_law_csr(rng, 2000, dev)
    X = to_t(randn(rng, 2000, 33), dev)
    first = spmm(A, X).cpu().numpy()
    for _ in range(25):
        np.testing.assert_array_equal(spmm(A, X).cpu().numpy(), first)


def test_bipartite_lightgcn_propagation(dev):
    """Symmetric bipartite adjacency + self loops + sym-normalization, 3 layers, dense oracle."""
    rng = np.random.default_rng(2024)
    n_users, n_items, F = 50, 70, 16
    n = n_users + n_items
    u, i = np.nonzero(rng.random((n_users, n_items)) < 0.08)
    row, col = np.concatenate([u, i + n_users]), np.concatenate([i + n_users, u])
    A = from_coo(row, col, np.ones(row.size), (n, n), dev)
    A = A.add_self_loops(1.0).sym_normalize()
    D = np.zeros((n, n))
    D[u, i + n_users] = 1.0
    D[i + n_users, u] = 1.0
    D += np.eye(n)
    deg = D.sum(1)
    Dn = D / np.sqrt(np.outer(deg, deg))
    got = randn(rng, n, F)
    exp = got.astype(np.float64)
    for _ in range(3):
        got, exp = run(A, got), Dn @ exp
    np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-5)


# ============================================================ 3. algebraic properties
@pytest.mark.parametrize("seed", SEEDS)
def test_linearity_in_X(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 30, 25, 200, dev)
    X, Y = randn(rng, 25, 6), randn(rng, 25, 6)
    XY = (X.astype(np.float64) + Y.astype(np.float64)).astype(DT.np)
    rhs = run(A, X).astype(np.float64) + run(A, Y).astype(np.float64)
    ap = scipy_oracle(A, X)[1] + scipy_oracle(A, Y)[1]
    assert_close(run(A, XY), rhs, ap, max_row_nnz(A), slack=4.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_scaling_by_power_of_two_is_exact(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 30, 25, 200, dev)
    X = randn(rng, 25, 6)
    base = run(A, X)
    for c in (2.0, 0.5, -1.0):
        np.testing.assert_array_equal(run(A, c * X), c * base)


@pytest.mark.parametrize("seed", SEEDS)
def test_general_scaling_within_bound(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 30, 25, 200, dev)
    X = randn(rng, 25, 6)
    c = 0.37
    Xc = (np.float64(c) * X).astype(DT.np)
    exp, ap, k = scipy_oracle(A, X)
    assert_close(run(A, Xc), c * exp, c * ap, k, slack=4.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_A_times_identity_recovers_A(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 17, 13, 60, dev)
    np.testing.assert_array_equal(run(A, np.eye(13, dtype=DT.np)), A.to_scipy().toarray())


@pytest.mark.parametrize("seed", SEEDS)
def test_additivity_in_A(dev, seed):
    rng = np.random.default_rng(seed)
    A, B = rand_csr(rng, 20, 15, 70, dev), rand_csr(rng, 20, 15, 70, dev)
    S = A.to_scipy().toarray().astype(np.float64) + B.to_scipy().toarray().astype(np.float64)
    C = from_dense(S.astype(DT.np), dev)
    X = randn(rng, 15, 5)
    rhs = run(A, X).astype(np.float64) + run(B, X).astype(np.float64)
    ap = scipy_oracle(A, X)[1] + scipy_oracle(B, X)[1]
    assert_close(run(C, X), rhs, ap, max_row_nnz(A) + max_row_nnz(B), slack=4.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_row_permutation_equivariance_is_exact(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 25, 18, 100, dev)
    perm = rng.permutation(25)
    Ap = from_scipy(A.to_scipy()[perm], dev)
    X = randn(rng, 18, 7)
    np.testing.assert_array_equal(run(Ap, X), run(A, X)[perm])


@pytest.mark.parametrize("seed", SEEDS)
def test_column_permutation_invariance(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 25, 18, 100, dev)
    q = rng.permutation(18)
    Aq = from_scipy(A.to_scipy()[:, q], dev)  # Aq[:, j] = A[:, q[j]]
    X = randn(rng, 18, 7)
    assert_close(run(Aq, X[q]), *scipy_oracle(A, X), slack=2.0)


@pytest.mark.parametrize("shape", [(30, 30), (20, 35), (35, 20)])
@pytest.mark.parametrize("seed", [0, 1])
def test_adjoint_identity_uses_transpose(dev, shape, seed):
    """<A X, Y> == <X, A^T Y>: the identity the autodiff backward pass relies on."""
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, *shape, 200, dev)
    X, Y = randn(rng, shape[1], 4), randn(rng, shape[0], 4)
    lhs = np.vdot(run(A, X).astype(np.float64), Y.astype(np.float64))
    rhs = np.vdot(X.astype(np.float64), run(A.T, Y).astype(np.float64))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_transpose_product_matches_scipy_transpose(dev, seed):
    rng = np.random.default_rng(seed)
    A = rand_csr(rng, 22, 31, 120, dev)
    Y = randn(rng, 22, 4)
    S = A.to_scipy().astype(np.float64)
    Y64 = Y.astype(np.float64)
    k = int(np.diff(A.to_scipy().tocsc().indptr).max())
    assert_close(run(A.T, Y), S.T @ Y64, abs(S).T @ np.abs(Y64), k)


@pytest.mark.parametrize("seed", SEEDS)
def test_block_diagonal_equals_independent_products(dev, seed):
    rng = np.random.default_rng(seed)
    A1, A2 = rand_csr(rng, 12, 9, 40, dev), rand_csr(rng, 7, 11, 30, dev)
    Ab = from_scipy(sp.block_diag([A1.to_scipy(), A2.to_scipy()], format="csr"), dev)
    X1, X2 = randn(rng, 9, 5), randn(rng, 11, 5)
    np.testing.assert_array_equal(
        run(Ab, np.vstack([X1, X2])), np.vstack([run(A1, X1), run(A2, X2)])
    )


# ============================================================ 4. `out` semantics
@pytest.mark.parametrize("fill", [np.nan, np.inf, -np.inf, 12345.0, 3e38])
def test_out_prefill_never_leaks(dev, fill):
    """Rows of empty A rows must be zeroed too; stale contents may not survive."""
    rng = np.random.default_rng(1)
    A = from_coo([1, 1, 2, 4, 4], [0, 3, 2, 1, 4], randn(rng, 5), (7, 5), dev)
    X = randn(rng, 5, 4)
    fresh = run(A, X)
    out = to_t(np.full((7, 4), fill), dev)
    ret = spmm(A, to_t(X, dev), out=out)
    assert ret is out
    np.testing.assert_array_equal(out.cpu().numpy(), fresh)


def test_out_prefill_with_nnz_zero(dev):
    A = from_coo([], [], [], (4, 5), dev)
    out = to_t(np.full((4, 3), np.nan), dev)
    spmm(A, to_t(np.ones((5, 3)), dev), out=out)
    assert np.all(out.cpu().numpy() == 0)


def test_repeated_calls_into_same_out(dev):
    rng = np.random.default_rng(2)
    A = rand_csr(rng, 12, 9, 40, dev)
    out = torch.empty((12, 4), device=dev, dtype=DT.torch)
    for _ in range(3):
        X = randn(rng, 9, 4)
        spmm(A, to_t(X, dev), out=out)
        assert_close(out.cpu().numpy(), *scipy_oracle(A, X))


def test_out_validation(dev):
    rng = np.random.default_rng(11)
    A = rand_csr(rng, 6, 5, 20, dev)
    X = to_t(randn(rng, 5, 3), dev)
    ok = torch.empty((6, 3), device=dev, dtype=DT.torch)
    assert spmm(A, X, out=ok) is ok  # a correctly shaped out is valid
    with pytest.raises(ValueError):
        spmm(A, X, out=torch.empty((6, 4), device=dev, dtype=DT.torch))
    with pytest.raises(ValueError):
        spmm(A, X, out=torch.empty((5, 3), device=dev, dtype=DT.torch))
    with pytest.raises(ValueError):
        spmm(A, X, out=torch.empty((18,), device=dev, dtype=DT.torch))
    with pytest.raises(ValueError):  # non-compact out
        spmm(A, X, out=to_t(np.zeros((3, 6)), dev).permute(1, 0))
    with pytest.raises(TypeError):
        spmm(A, X, out=np.zeros((6, 3), DT.np))


def test_out_must_not_alias_X(dev):
    rng = np.random.default_rng(12)
    A = rand_csr(rng, 5, 5, 15, dev)  # square so shapes match
    X = to_t(randn(rng, 5, 3), dev)
    with pytest.raises(ValueError):
        spmm(A, X, out=X)
    with pytest.raises(ValueError):  # different object, same buffer
        spmm(A, X, out=X.reshape((5, 3)))


def test_out_on_other_device_rejected(dev, other_dev):
    rng = np.random.default_rng(13)
    A = rand_csr(rng, 6, 5, 20, dev)
    with pytest.raises(ValueError):
        spmm(
            A,
            to_t(randn(rng, 5, 3), dev),
            out=torch.empty((6, 3), device=other_dev, dtype=DT.torch),
        )


# ============================================================ 5. input handling
def test_non_compact_permuted_X(dev):
    rng = np.random.default_rng(14)
    A = rand_csr(rng, 10, 12, 40, dev)
    Xnp = randn(rng, 12, 5)
    Xt = to_t(np.ascontiguousarray(Xnp.T), dev).permute(1, 0)  # (12, 5), strided view
    assert not Xt.is_contiguous()
    assert_close(spmm(A, Xt).cpu().numpy(), *scipy_oracle(A, Xnp))


def test_X_view_with_offset(dev):
    rng = np.random.default_rng(15)
    A = rand_csr(rng, 10, 12, 40, dev)
    big = randn(rng, 15, 6)
    view = to_t(big, dev)[3:, :]
    assert view.shape == (12, 6)
    assert_close(spmm(A, view).cpu().numpy(), *scipy_oracle(A, big[3:]))


def test_F_equals_one_via_reshape(dev):
    rng = np.random.default_rng(16)
    A = rand_csr(rng, 10, 12, 40, dev)
    vec = randn(rng, 12)
    X = to_t(vec, dev).reshape((12, 1))
    assert_close(spmm(A, X).cpu().numpy(), *scipy_oracle(A, vec.reshape(12, 1)))


@pytest.mark.parametrize("n_rows,n_cols,F", [(40, 5000, 3), (30, 30, 600), (5000, 40, 2)])
def test_tall_and_wide_X(dev, n_rows, n_cols, F):
    rng = np.random.default_rng(17)
    A = rand_csr(rng, n_rows, n_cols, 300, dev)
    check_against_oracles(A, randn(rng, n_cols, F))


@pytest.mark.parametrize("scale", ["subnormal", 1e-30, 1.0, 1e30])
def test_extreme_magnitudes_stay_finite_and_accurate(dev, scale):
    if scale == "subnormal":
        scale = float(DT.info.tiny) / 100
    rng = np.random.default_rng(18)
    A = rand_csr(rng, 20, 20, 80, dev)
    X = (randn(rng, 20, 5) * DT.np(scale)).astype(DT.np)
    assert_close(run(A, X), *loop_oracle(A, X), slack=4.0)


def test_zero_and_negative_X(dev):
    rng = np.random.default_rng(19)
    A = rand_csr(rng, 20, 20, 80, dev)
    assert np.all(run(A, np.zeros((20, 4), DT.np)) == 0)
    X = -np.abs(randn(rng, 20, 4))
    assert_close(run(A, X), *loop_oracle(A, X))


def test_overflow_becomes_inf(dev):
    big = float(DT.info.max) / 10
    A = from_coo([0, 1], [0, 0], [big, big], (2, 1), dev)
    assert np.all(np.isposinf(run(A, np.array([[100.0]]))))
    assert np.all(np.isneginf(run(A, np.array([[-100.0]]))))


def test_cancellation_stays_within_bound(dev):
    A = from_coo([0, 0, 0, 0], [0, 1, 2, 3], [1.0, 1.0, 1.0, 1.0], (1, 4), dev)
    X = np.array([[1e8], [1.0], [-1e8], [1.0]], DT.np)  # exact sum is 2
    assert_close(run(A, X), *loop_oracle(A, X))


# ------------------------------------------------------------ non-finite values
def test_unreferenced_nonfinite_rows_do_not_propagate(dev):
    A = from_coo([0, 1, 1, 3], [0, 0, 2, 2], [1.0, 2.0, 3.0, 4.0], (4, 3), dev)
    X = np.array([[1, 2], [np.nan, np.inf], [5, 6]], DT.np)  # row 1 is never referenced
    np.testing.assert_array_equal(run(A, X), [[1, 2], [17, 22], [0, 0], [20, 24]])


def test_explicit_zero_times_nonfinite_gives_nan(dev):
    A = from_coo([0, 1, 1, 2], [0, 0, 1, 2], [0.0, 2.0, 0.0, 5.0], (4, 3), dev)
    X = np.array([[np.inf, 1], [np.nan, 2], [7, 3]], DT.np)
    # row0: 0*inf = nan, 0*1 = 0   | row1: 2*inf + 0*nan = nan, 2*1 + 0*2 = 2
    # row2: 5*[7,3]                | row3: empty row
    np.testing.assert_array_equal(run(A, X), [[np.nan, 0], [np.nan, 2], [35, 15], [0, 0]])


def test_referenced_infinities_propagate_with_sign(dev):
    A = from_coo([0, 0, 1], [0, 1, 0], [1.0, 1.0, -1.0], (2, 2), dev)
    X = np.array([[np.inf], [-np.inf]], DT.np)
    np.testing.assert_array_equal(run(A, X), [[np.nan], [-np.inf]])  # inf + -inf, and -1 * inf


def test_random_matrix_with_sprinkled_nonfinite_values(dev):
    rng = np.random.default_rng(20)
    A = rand_csr(rng, 40, 30, 150, dev)
    X = randn(rng, 30, 6)
    X[rng.integers(0, 30, 6), rng.integers(0, 6, 6)] = np.nan
    X[rng.integers(0, 30, 6), rng.integers(0, 6, 6)] = np.inf
    X[rng.integers(0, 30, 6), rng.integers(0, 6, 6)] = -np.inf
    assert_special_equal(run(A, X), loop_oracle(A, X)[0])


# ============================================================ 6. validation and error paths
def test_type_validation(dev):
    rng = np.random.default_rng(21)
    A = rand_csr(rng, 4, 4, 10, dev)
    X = to_t(np.ones((4, 2)), dev)
    with pytest.raises(TypeError):
        spmm("not-a-matrix", X)
    with pytest.raises(TypeError):
        spmm(A.to_scipy(), X)
    with pytest.raises(TypeError):
        spmm(A.to_dense(), X)
    with pytest.raises(TypeError):
        spmm(A, np.ones((4, 2), DT.np))
    with pytest.raises(TypeError):
        spmm(A, None)


def test_dimension_validation(dev):
    rng = np.random.default_rng(22)
    A = rand_csr(rng, 4, 6, 10, dev)
    with pytest.raises(ValueError):  # inner dimension mismatch
        spmm(A, to_t(np.ones((5, 2)), dev))
    with pytest.raises(ValueError):
        spmm(A, to_t(np.ones((7, 2)), dev))
    with pytest.raises(ValueError):  # 1-D X
        spmm(A, to_t(np.ones(6), dev))
    with pytest.raises(ValueError):  # 3-D X
        spmm(A, to_t(np.ones((6, 2, 1)), dev))


def test_device_mismatch(dev, other_dev):
    A = rand_csr(np.random.default_rng(23), 4, 4, 10, dev)
    with pytest.raises(ValueError):
        spmm(A, to_t(np.ones((4, 2)), other_dev))


def test_unsupported_device_raises_not_implemented(other_dev):
    A = from_coo([0], [0], [1.0], (2, 2), other_dev)
    A_empty = from_coo([], [], [], (2, 2), other_dev)
    for M in (A, A_empty):  # even for trivial inputs
        with pytest.raises(NotImplementedError):
            spmm(M, to_t(np.ones((2, 2)), other_dev))


@pytest.mark.parametrize("bad", [torch.float16, torch.int64, torch.complex64])
def test_unsupported_X_dtype(dev, bad):
    A = from_coo([0], [0], [1.0], (2, 2), dev)
    with pytest.raises(TypeError):
        spmm(A, torch.ones(2, 2, dtype=bad, device=dev))


def test_dtype_mismatch_is_rejected_not_converted(dev):
    A = from_coo([0], [0], [1.0], (2, 2), dev)
    other = torch.float64 if DT.torch == torch.float32 else torch.float32
    with pytest.raises(TypeError):
        spmm(A, torch.ones(2, 2, dtype=other, device=dev))
    with pytest.raises(TypeError):
        spmm(A, to_t(np.ones((2, 2)), dev), out=torch.empty(2, 2, dtype=other, device=dev))


def test_sparse_X_is_rejected(dev):
    A = from_coo([0], [0], [1.0], (2, 2), dev)
    with pytest.raises(TypeError):
        spmm(A, to_t(np.eye(2), dev).to_sparse())


# ============================================================ 7. zero-size cases
def test_zero_rows(dev):
    A = from_coo([], [], [], (0, 5), dev)
    assert run(A, np.ones((5, 3), DT.np)).shape == (0, 3)


def test_zero_columns(dev):
    A = from_coo([], [], [], (4, 0), dev)
    got = run(A, np.zeros((0, 3), DT.np))
    assert got.shape == (4, 3) and np.all(got == 0)


def test_nnz_zero(dev):
    A = from_coo([], [], [], (4, 5), dev)
    got = run(A, np.ones((5, 3), DT.np))
    assert got.shape == (4, 3) and np.all(got == 0)


def test_F_zero_is_characterized(dev):
    """Under-specified: currently returns an empty (n_rows, 0) result without calling the kernel."""
    A = from_coo([0], [0], [1.0], (1, 1), dev)
    assert run(A, np.empty((1, 0), DT.np)).shape == (1, 0)


def test_one_by_one(dev):
    A = from_coo([0], [0], [3.0], (1, 1), dev)
    np.testing.assert_array_equal(run(A, np.array([[2.0, -1.0]], DT.np)), [[6.0, -3.0]])


# ============================================================ 8. caching and mutation
def test_inputs_and_cached_arrays_not_mutated(dev):
    rng = np.random.default_rng(25)
    A = rand_csr(rng, 30, 20, 120, dev)
    Xnp = randn(rng, 20, 5)
    X = to_t(Xnp, dev)
    snap = [a.cpu().numpy().copy() for a in (A.indptr, A.indices, A.values)]
    host = [A.indptr_np.copy(), A.indices_np.copy(), A.values_np.copy()]
    spmm(A, X)
    spmm(A, X)
    np.testing.assert_array_equal(X.cpu().numpy(), Xnp)
    for before, arr in zip(snap, (A.indptr, A.indices, A.values)):
        np.testing.assert_array_equal(arr.cpu().numpy(), before)
    for before, arr in zip(host, (A.indptr_np, A.indices_np, A.values_np)):
        np.testing.assert_array_equal(arr, before)


def test_repeated_calls_are_bitwise_identical(dev):
    rng = np.random.default_rng(26)
    A = rand_csr(rng, 18, 18, 80, dev)
    X = randn(rng, 18, 6)
    np.testing.assert_array_equal(run(A, X), run(A, X))


def test_with_values_changes_result_but_not_original(dev):
    rng = np.random.default_rng(27)
    A = rand_csr(rng, 20, 15, 70, dev)
    X = randn(rng, 15, 4)
    before = run(A, X)
    B = A.with_values(2.0 * A.values_np)
    np.testing.assert_array_equal(run(B, X), 2.0 * before)
    np.testing.assert_array_equal(run(A, X), before)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_index_dtypes_give_identical_results(dev, index_dtype):
    rng = np.random.default_rng(28)
    A = power_law_csr(rng, 300, dev)
    B = from_scipy(A.to_scipy(), dev, index_dtype=index_dtype)
    assert B.indptr.dtype == B.indices.dtype == index_dtype
    X = randn(rng, 300, 33)
    np.testing.assert_array_equal(run(B, X), run(A, X))
    np.testing.assert_array_equal(run(B.T, X), run(A.T, X))


# ============================================================ 9. PyTorch-specific behavior
@pytest.mark.parametrize("threads", [2, 3, 8])
def test_result_does_not_depend_on_thread_count(threads):
    rng = np.random.default_rng(29)
    A = power_law_csr(rng, 3000, "cpu")
    X = randn(rng, 3000, 33)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        want = run(A, X)
        torch.set_num_threads(threads)
        np.testing.assert_array_equal(run(A, X), want)
    finally:
        torch.set_num_threads(before)


def test_lazily_negated_X(dev):
    """x.conj().imag is a view whose memory holds the opposite sign of its values."""
    rng = np.random.default_rng(32)
    A = rand_csr(rng, 10, 12, 40, dev)
    Xnp = randn(rng, 12, 1)
    z = torch.complex(torch.zeros_like(to_t(Xnp, dev)), to_t(-Xnp, dev))
    X = z.conj().imag
    assert X.is_neg()
    np.testing.assert_array_equal(spmm(A, X).cpu().numpy(), run(A, Xnp))


def test_gradients_are_never_dropped_silently(dev):
    A = from_coo([0], [0], [1.0], (2, 2), dev)
    X = to_t(np.ones((2, 2)), dev).requires_grad_()
    with pytest.raises(RuntimeError, match="requires grad"):
        spmm(A, X)
    with torch.no_grad():
        assert not spmm(A, X).requires_grad
    assert not spmm(A, X.detach()).requires_grad


def test_writing_to_out_is_visible_to_autograd(dev):
    """Overwriting a tensor that a pending backward() needs must raise, not corrupt it."""
    A = from_coo([0, 1], [0, 1], [2.0, 3.0], (2, 2), dev)
    X = to_t(np.ones((2, 2)), dev)
    buf, w = X.clone(), X.clone().requires_grad_()
    loss = (w * buf).sum()  # backward needs buf
    spmm(A, X, out=buf)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_out_may_be_a_disjoint_part_of_the_same_buffer(dev):
    rng = np.random.default_rng(33)
    A = rand_csr(rng, 5, 5, 15, dev)
    buf = to_t(randn(rng, 10, 3), dev)
    want = spmm(A, buf[:5]).clone()
    spmm(A, buf[:5], out=buf[5:])
    assert torch.equal(buf[5:], want)
    with pytest.raises(ValueError):  # partial overlap
        ops.spmm(A, buf[:5], out=buf[3:8])


# ============================================================ 10. scale and limits (slow)
@pytest.mark.slow
def test_large_random_matrix_matches_scipy(dev):
    rng = np.random.default_rng(30)
    n, nnz = 100_000, 1_000_000
    A = rand_csr(rng, n, n, nnz, dev)
    X = randn(rng, n, 64)
    assert_close(run(A, X), *scipy_oracle(A, X))


@pytest.mark.slow
def test_huge_shape_tiny_nnz_has_no_dense_cost(dev):
    """A 10^6 x 10^6 matrix with 10 entries must not cost O(rows * cols) anywhere."""
    rng = np.random.default_rng(31)
    n = 10**6
    A = from_coo(rng.integers(0, n, 10), rng.integers(0, n, 10), randn(rng, 10), (n, n), dev)
    X = randn(rng, n, 4)
    assert_close(run(A, X), *scipy_oracle(A, X))


@pytest.mark.slow
def test_column_indices_above_2_to_24_are_exact(dev):
    """Integers above 2**24 are not all representable in float32."""
    n_cols = (1 << 24) + 4
    cols = [(1 << 24) + 1, (1 << 24) + 3]
    A = from_coo([0, 1], cols, [2.0, 3.0], (2, n_cols), dev)
    X = np.zeros((n_cols, 1), DT.np)
    X[cols, 0] = 5.0, 7.0
    np.testing.assert_array_equal(run(A, X), [[10.0], [21.0]])
