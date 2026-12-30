"""Adversarial tests for gnnsparse.csr.

Values are float32 unless a test says otherwise. CSR structure comparisons are exact.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from gnnsparse import CSRMatrix

RTOL = 1e-5
ATOL = 1e-6


def make(coo, shape, device):
    """Construct a matrix from (row, col, value) triples."""
    if coo:
        row, col, val = zip(*coo)
    else:
        row, col, val = [], [], []
    return CSRMatrix.from_coo(row, col, val, shape=shape, device=device)


def dense_oracle(coo, shape):
    """Accumulate COO entries independently using NumPy indexed addition."""
    out = np.zeros(shape, dtype=np.float64)
    for r, c, v in coo:
        out[r, c] += v
    return out.astype(np.float32)


def assert_dense(actual, expected):
    """Compare dense results with explicit float32 tolerances."""
    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=RTOL, atol=ATOL)


def assert_same_structure(a, b):
    """Require exact equality of the canonical CSR representation."""
    assert a.shape == b.shape
    np.testing.assert_array_equal(a.indptr_np, b.indptr_np)
    np.testing.assert_array_equal(a.indices_np, b.indices_np)


def csr_from_dense(a, device):
    """Build a CSR matrix from an independent dense oracle."""
    return CSRMatrix.from_dense(np.asarray(a, dtype=np.float32), device=device)


# ---------------------------------------------------------------------------
# Construction and independent SciPy / NumPy oracles


@pytest.mark.parametrize(
    "shape,coo",
    [
        pytest.param((0, 0), [], id="empty-00"),
        pytest.param((0, 7), [], id="zero-rows"),
        pytest.param((7, 0), [], id="zero-cols"),
        pytest.param((1, 1), [(0, 0, 3)], id="scalar"),
        pytest.param((1, 9), [(0, 0, 1), (0, 8, 2)], id="one-row"),
        pytest.param((9, 1), [(0, 0, 1), (8, 0, 2)], id="one-col"),
        pytest.param((5, 8), [(2, 1, 4)], id="mostly-empty"),
        pytest.param((5, 8), [(3, c, c + 1) for c in range(8)], id="single-dense-row"),
        pytest.param((5, 5), [(r, c, 1) for r in range(5) for c in range(5)], id="fully-dense"),
        pytest.param((6, 6), [(i, i, 1) for i in range(6)], id="identity"),
        pytest.param((6, 6), [(i, i, i + 1) for i in range(6)], id="diagonal"),
        pytest.param((5, 5), [(i, (i + 1) % 5, 1) for i in range(5)], id="permutation"),
        pytest.param(
            (6, 7), [(0, 3, 2), (0, 3, 4), (5, 0, -2)], id="duplicates-and-negative-value"
        ),
    ],
)
def test_from_coo_matches_dense_oracle(shape, coo, dev):
    """COO construction accumulates duplicates and preserves the specified shape."""
    a = make(coo, shape, dev)
    expected = dense_oracle(coo, shape)
    assert a.shape == shape
    assert a.nnz == int(np.count_nonzero(expected))
    assert_dense(a.to_dense(), expected)
    a.validate()


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32])
def test_from_coo_accepts_integer_indices(dtype, dev):
    """COO construction accepts common integer index dtypes."""
    a = CSRMatrix.from_coo(
        np.array([1, 0], dtype=dtype),
        np.array([2, 1], dtype=dtype),
        np.array([4, 3], dtype=np.float32),
        shape=(2, 3),
        device=dev,
    )
    np.testing.assert_array_equal(a.indptr_np, [0, 1, 2])
    np.testing.assert_array_equal(a.indices_np, [1, 2])
    np.testing.assert_allclose(a.values_np, [3, 4], rtol=0, atol=0)


@pytest.mark.parametrize(
    "arr",
    [
        np.array([[0, 2, 0], [3, 0, 4]], dtype=np.float64),
        np.array([[0, 2, 0], [3, 0, 4]], dtype=np.int64),
        np.array([[0, 2, 0], [3, 0, 4]], dtype=np.float32),
        np.array([[0, 2, 0], [3, 0, 4]], dtype=np.int32),
    ],
    ids=["float64", "int64", "float32", "int32"],
)
def test_from_dense_matches_input(arr, dev):
    """Dense construction retains all nonzero entries and their values."""
    a = CSRMatrix.from_dense(arr, device=dev)
    assert_dense(a.to_dense(), arr.astype(np.float32))
    assert a.nnz == np.count_nonzero(arr)


def test_from_dense_accepts_device_tensor(dev):
    """Dense construction accepts a tensor."""
    raw = np.array([[0, 1], [2, 0]], dtype=np.float32)
    a = CSRMatrix.from_dense(torch.tensor(raw, device=dev), device=dev)
    assert_dense(a.to_dense(), raw)


@pytest.mark.parametrize(
    "fmt",
    ["coo", "csc", "lil", "dia", "csr"],
    ids=["coo", "csc", "lil", "dia", "csr"],
)
def test_from_scipy_formats_match_dense(fmt, dev):
    """Every supported SciPy sparse format converts to the same dense matrix."""
    raw = np.array([[0, 2, 0, 0], [3, 0, 4, 0], [0, 0, 0, 5]], dtype=np.float32)
    source = getattr(sp, fmt + "_matrix")(raw)
    a = CSRMatrix.from_scipy(source, device=dev)
    assert_dense(a.to_dense(), raw)
    a.validate()


def test_from_scipy_sorts_unsorted_indices(dev):
    """SciPy conversion produces strictly increasing columns within every row."""
    source = sp.csr_matrix(
        (
            np.array([3, 1, 2], np.float32),
            np.array([2, 0, 1], np.int32),
            np.array([0, 3], np.int32),
        ),
        shape=(1, 3),
    )
    assert not source.has_sorted_indices
    a = CSRMatrix.from_scipy(source, device=dev)
    np.testing.assert_array_equal(a.indices_np, [0, 1, 2])
    assert_dense(a.to_dense(), np.array([[1, 2, 3]], np.float32))


def test_from_scipy_sums_duplicates(dev):
    """A SciPy CSR matrix may hold the same coordinate twice; conversion sums the values."""
    source = sp.csr_matrix(
        (np.array([2, 3, 4], np.float32), np.array([1, 1, 0]), np.array([0, 2, 3])), shape=(2, 2)
    )
    assert source.nnz == 3
    a = CSRMatrix.from_scipy(source, device=dev)
    assert_dense(a.to_dense(), np.array([[0, 5], [4, 0]], np.float32))


def test_from_scipy_preserves_explicit_zeros(dev):
    """Explicit stored zeros have documented structural behavior after conversion."""
    source = sp.csr_matrix(
        (np.array([0, 2], np.float32), np.array([0, 1], np.int32), np.array([0, 2], np.int32)),
        shape=(1, 2),
    )
    a = CSRMatrix.from_scipy(source, device=dev)
    assert_dense(a.to_dense(), np.array([[0, 2]], np.float32))
    # Conversion is allowed to retain explicitly stored zeros.
    assert a.nnz in (1, 2)
    a.validate()


@pytest.mark.parametrize(
    "coo,shape",
    [
        ([(0, 0, 1), (0, 0, 2)], (1, 1)),
        ([(1, 2, 1), (1, 2, 0)], (2, 3)),
    ],
    ids=["duplicate-nonzero", "duplicate-with-zero"],
)
def test_sum_duplicates_false_rejects_duplicates(coo, shape, dev):
    """Disabling duplicate summation rejects repeated coordinates."""
    row, col, val = zip(*coo)
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(row, col, val, shape=shape, device=dev, sum_duplicates=False)


def test_duplicate_values_are_summed_before_float32_storage(dev):
    """Duplicate accumulation uses the supplied values before final float32 storage."""
    a = CSRMatrix.from_coo(
        [0, 0, 0],
        [0, 0, 0],
        [1e8, 1, -1e8],
        shape=(1, 1),
        device=dev,
    )
    expected = dense_oracle([(0, 0, 1e8), (0, 0, 1), (0, 0, -1e8)], (1, 1))
    assert_dense(a.to_dense(), expected)


@pytest.mark.parametrize(
    "row,col,val,shape",
    [
        ([0], [], [1], (1, 1)),
        ([0], [0], [1, 2], (1, 1)),
        ([-1], [0], [1], (1, 1)),
        ([1], [0], [1], (1, 1)),
        ([0], [-1], [1], (1, 1)),
        ([0], [1], [1], (1, 1)),
        ([0], [0], [1], (-1, 1)),
        ([0], [0], [1], (1, -1)),
    ],
    ids=[
        "row-col-length-mismatch",
        "value-length-mismatch",
        "negative-row",
        "row-out-of-range",
        "negative-col",
        "col-out-of-range",
        "negative-rows",
        "negative-cols",
    ],
)
def test_from_coo_rejects_invalid_inputs(row, col, val, shape, dev):
    """COO construction rejects mismatched lengths and invalid bounds."""
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(row, col, val, shape=shape, device=dev)


def test_from_coo_empty_shape_inference(dev):
    """An empty COO input infers a zero-by-zero shape."""
    a = CSRMatrix.from_coo([], [], device=dev)
    assert a.shape == (0, 0)
    assert a.nnz == 0
    assert_dense(a.to_dense(), np.zeros((0, 0), np.float32))


def test_from_coo_shape_inference(dev):
    """COO shape inference includes the maximum observed row and column."""
    a = CSRMatrix.from_coo([2, 0], [4, 1], [7, 3], device=dev)
    assert a.shape == (3, 5)
    assert_dense(a.to_dense(), dense_oracle([(2, 4, 7), (0, 1, 3)], (3, 5)))


# ---------------------------------------------------------------------------
# Properties, conversion, transpose, and graph operations


def test_basic_properties(dev):
    """Shape, dimensions, nnz, density, and row counts are mutually consistent."""
    a = make([(0, 1, 2), (2, 0, 4), (2, 2, 5)], (3, 4), dev)
    assert a.shape == (3, 4)
    assert a.n_rows == 3
    assert a.n_cols == 4
    assert a.nnz == 3
    assert a.density == pytest.approx(3 / 12)
    np.testing.assert_array_equal(a.row_nnz, [1, 0, 2])
    assert int(a.row_nnz.sum()) == a.nnz


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (4, 0), (1, 1), (2, 7)])
def test_empty_matrix_shapes(shape, dev):
    """Empty CSR matrices preserve valid dimensions and have zero density."""
    a = CSRMatrix.from_coo([], [], [], shape=shape, device=dev)
    assert a.nnz == 0
    assert a.density == 0.0
    np.testing.assert_array_equal(a.indptr_np, np.zeros(shape[0] + 1, np.int32))
    assert_dense(a.to_dense(), np.zeros(shape, np.float32))
    a.validate()


def test_to_scipy_round_trip(dev):
    """SciPy conversion preserves shape, values, and canonical structure."""
    raw = np.array([[0, 2, 0], [3, 0, 4]], np.float32)
    a = CSRMatrix.from_dense(raw, device=dev)
    b = a.to_scipy()
    assert sp.isspmatrix_csr(b)
    assert b.shape == raw.shape
    np.testing.assert_allclose(b.toarray(), raw, rtol=RTOL, atol=ATOL)
    c = CSRMatrix.from_scipy(b, device=dev)
    assert_same_structure(a, c)
    np.testing.assert_allclose(a.values_np, c.values_np, rtol=0, atol=0)


def test_transpose_matches_scipy(dev):
    """Transpose matches the independent SciPy transpose oracle."""
    raw = np.array([[0, 2, 0], [3, 0, 4]], np.float32)
    a = CSRMatrix.from_dense(raw, device=dev)
    assert_dense(a.T.to_dense(), raw.T)
    np.testing.assert_array_equal(a.T.indptr_np, a.to_scipy().T.tocsr().indptr)
    np.testing.assert_array_equal(a.T.indices_np, a.to_scipy().T.tocsr().indices)


def test_transpose_is_cached_and_links_back(dev):
    """Repeated access returns the same object, whose transpose is the original."""
    a = make([(0, 1, 2), (1, 2, 3)], (3, 3), dev)
    assert a.T is a.T
    assert a.T.T is a


def test_nonsymmetric_matrix_reports_false(dev):
    """A nonsymmetric matrix does not alias its transpose."""
    a = make([(0, 1, 2)], (2, 2), dev)
    assert a.T is not a
    assert a.is_symmetric is False


@pytest.mark.parametrize("fill", [1.0, 0.0, -2.0, 0.25])
def test_add_self_loops(fill, dev):
    """The fill is added to existing diagonal entries and creates the missing ones."""
    raw = np.array([[0, 2, 0], [3, 4, 0], [0, 0, 0]], np.float32)
    a = csr_from_dense(raw, dev)
    assert_dense(a.add_self_loops(fill=fill).to_dense(), raw + fill * np.eye(3, dtype=np.float32))


def test_add_self_loops_fills_with_one_by_default(dev):
    a = CSRMatrix.from_coo([], [], shape=(3, 3), device=dev)
    assert_dense(a.add_self_loops().to_dense(), np.eye(3, dtype=np.float32))


@pytest.mark.parametrize(
    "raw",
    [
        [[2, 1, 0], [1, 3, 1], [0, 1, 0]],
        [[1, 2, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 2, 0], [0, 0, 0]],
        [[1, -1], [2, 2]],
        [[-2, 1], [1, 3]],
    ],
    ids=["symmetric", "rectangular", "empty-rows-and-columns", "zero-sum-row", "negative-sums"],
)
def test_sym_normalize_matches_dense_formula(raw, dev):
    """Rows and columns are divided by the root of their sum, or zeroed if it is not positive."""
    raw = np.array(raw, np.float32)

    def scale(sums):
        return np.array([1 / np.sqrt(x) if x > 0 else 0 for x in sums], np.float32)

    expected = scale(raw.sum(1))[:, None] * raw * scale(raw.sum(0))
    assert_dense(csr_from_dense(raw, dev).sym_normalize().to_dense(), expected)


def test_with_values_replaces_only_values(dev):
    """with_values preserves the original sparsity structure and replaces values."""
    a = make([(0, 1, 2), (1, 0, 3)], (2, 2), dev)
    b = a.with_values(np.array([7, 8], np.float32))
    assert_same_structure(a, b)
    np.testing.assert_allclose(b.values_np, [7, 8], rtol=0, atol=0)
    np.testing.assert_allclose(a.values_np, [2, 3], rtol=0, atol=0)


@pytest.mark.parametrize("values", [[1], [1, 2, 3], []], ids=["too-short", "too-long", "empty"])
def test_with_values_rejects_wrong_length(values, dev):
    """with_values rejects a value array whose length differs from nnz."""
    a = make([(0, 0, 1), (1, 1, 2)], (2, 2), dev)
    with pytest.raises(ValueError):
        a.with_values(values)


def test_with_values_accepts_tensor(dev):
    """with_values accepts a tensor."""
    a = make([(0, 0, 1), (1, 1, 2)], (2, 2), dev)
    b = a.with_values(torch.tensor(np.array([3, 4], np.float32), device=dev))
    np.testing.assert_allclose(b.values_np, [3, 4], rtol=0, atol=0)


def test_to_returns_same_structure_on_target_device(dev):
    """to(device) preserves the CSR structure and numerical values."""
    a = make([(0, 1, 2), (2, 0, 4)], (3, 3), dev)
    b = a.to(dev)
    assert b is not a
    assert b.device == dev
    assert_same_structure(a, b)
    np.testing.assert_allclose(b.values_np, a.values_np, rtol=0, atol=0)


def test_device_tensor_dtypes(dev):
    """Device tensors use integer indices and match the host arrays."""
    a = make([(0, 1, 2), (2, 0, 4)], (3, 3), dev)
    assert a.indptr.dtype == a.indices.dtype == torch.int64
    assert a.values.dtype == torch.float32
    assert a.indptr.device == a.indices.device == a.values.device == dev
    np.testing.assert_array_equal(a.indptr.cpu().numpy(), a.indptr_np)
    np.testing.assert_array_equal(a.indices.cpu().numpy(), a.indices_np)


def test_device_arrays_are_cached(dev):
    """Repeated device property access returns the same cached array objects."""
    a = make([(0, 1, 2)], (2, 2), dev)
    assert a.indptr is a.indptr
    assert a.indices is a.indices
    assert a.values is a.values


def test_to_and_with_values_do_not_inherit_device_cache(dev):
    """Derived matrices create their own device-array caches."""
    a = make([(0, 1, 2)], (2, 2), dev)
    old_values = a.values
    b = a.with_values([9])
    c = a.to(dev)
    assert b.values is not old_values
    assert c.values is not old_values
    np.testing.assert_allclose(b.values.cpu().numpy(), [9], rtol=0, atol=0)
    np.testing.assert_allclose(a.values.cpu().numpy(), [2], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Validation and malformed structures


@pytest.mark.parametrize(
    "indptr,indices,values,shape",
    [
        ([0], [], [], (1, 1)),
        ([1, 1], [0], [1], (1, 1)),
        ([0, 1], [], [], (1, 1)),
        ([0, 2, 1], [0], [1], (2, 1)),
        ([0, 1], [0], [], (1, 1)),
        ([0, 1], [-1], [1], (1, 1)),
        ([0, 1], [1], [1], (1, 1)),
        ([0, 2], [0, 0], [1, 2], (1, 1)),
        ([0, 2], [1, 0], [1, 2], (1, 2)),
    ],
    ids=[
        "wrong-indptr-length",
        "start-nonzero",
        "end-not-nnz",
        "decreasing-indptr",
        "value-length-mismatch",
        "negative-column",
        "column-out-of-range",
        "duplicate-columns",
        "unsorted-columns",
    ],
)
def test_validate_rejects_invalid_csr(indptr, indices, values, shape, dev):
    """validate rejects malformed or noncanonical CSR structures."""
    # validate=False is necessary to construct deliberately malformed fixtures.
    a = CSRMatrix(indptr, indices, values, shape, device=dev, validate=False)
    with pytest.raises(ValueError):
        a.validate()


def test_validate_accepts_empty_rows(dev):
    """Validation permits empty rows when indptr is nondecreasing."""
    a = CSRMatrix([0, 0, 1, 1], [2], [4], (3, 3), device=dev)
    a.validate()
    np.testing.assert_array_equal(a.row_nnz, [0, 1, 0])


def test_validate_accepts_row_boundary_index_reset(dev):
    """Strict ordering is enforced within rows, not across row boundaries."""
    a = CSRMatrix([0, 2, 4], [0, 2, 0, 1], [1, 2, 3, 4], (2, 3), device=dev)
    a.validate()


def test_constructor_rejects_invalid_structure_by_default(dev):
    """The default constructor validates an invalid CSR structure."""
    with pytest.raises(ValueError):
        CSRMatrix([0, 2], [0], [1], (1, 1), device=dev)


# ---------------------------------------------------------------------------
# Index and value dtypes


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint32, np.uint64]
)
def test_constructor_accepts_integer_dtypes(dtype, dev):
    """Any integer index dtype is stored as int64 by default."""
    a = CSRMatrix(np.array([0, 1, 2], dtype), np.array([1, 0], dtype), [2, 3], (2, 2), device=dev)
    assert a.indptr_np.dtype == a.indices_np.dtype == np.int64
    assert a.indptr.dtype == a.indices.dtype == torch.int64
    np.testing.assert_array_equal(a.indices_np, [1, 0])


@pytest.mark.parametrize(
    "idx",
    [
        np.array([1.0], np.float32),
        np.array([1.7], np.float64),
        np.array([True]),
        np.array(["1"]),
        np.array([1 + 2j]),
        torch.tensor([1.0]),
    ],
    ids=["float32", "float64", "bool", "string", "complex", "float-tensor"],
)
def test_noninteger_indices_are_rejected_not_truncated(idx, dev):
    """Non-integer row, column and indptr inputs raise instead of being rounded."""
    with pytest.raises(TypeError):
        CSRMatrix.from_coo(idx, [0], [1], shape=(2, 2), device=dev)
    with pytest.raises(TypeError):
        CSRMatrix.from_coo([0], idx, [1], shape=(2, 2), device=dev)
    with pytest.raises(TypeError):
        CSRMatrix([0, 1], idx, [1], (1, 2), device=dev)


def test_uint64_indices_beyond_int64_are_rejected(dev):
    """Huge unsigned indices raise instead of wrapping to negative numbers."""
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(np.array([2**63], np.uint64), [0], [1], shape=(2, 2), device=dev)


def test_int32_index_dtype_is_kept_by_derived_matrices(dev):
    """index_dtype=int32 halves index memory and survives every derived matrix."""
    a = CSRMatrix.from_coo([0, 1], [1, 2], [1, 2], (3, 3), dev, index_dtype=torch.int32)
    derived = [a, a.T, a.to(dev), a.with_values([3, 4]), a.add_self_loops(), a.sym_normalize()]
    for m in derived:
        assert m.index_dtype == m.indptr.dtype == m.indices.dtype == torch.int32
        assert m.indptr_np.dtype == m.indices_np.dtype == np.int32


def test_int32_index_dtype_rejects_shapes_that_do_not_fit(dev):
    """A dimension beyond the int32 range needs int64 indices."""
    shape = (1, 2**31)
    with pytest.raises(ValueError):
        CSRMatrix.from_coo([0], [5], [1], shape, dev, index_dtype=torch.int32)
    a = CSRMatrix.from_coo([0], [2**31 - 1], [1], shape, dev)
    assert a.indices_np[0] == 2**31 - 1


def test_float64_matrix_keeps_precision_in_derived_matrices(dev):
    """dtype=float64 is never rounded through float32 on the way."""
    v = 1.0 + 2.0**-40  # not representable in float32
    a = CSRMatrix.from_coo([0, 1], [1, 2], [v, v], (3, 3), dev, dtype=torch.float64)
    for m in (a, a.T, a.to(dev), a.with_values([v, v]), a.add_self_loops(fill=0.0)):
        assert m.dtype == m.values.dtype == torch.float64
        assert v in m.values_np
    assert a.sym_normalize().dtype == torch.float64
    assert a.to_dense().dtype == torch.float64
    assert v in CSRMatrix.from_dense(a.to_dense(), dev, dtype=torch.float64).values_np
    assert a.to(dtype=torch.float32).values_np[0] == 1.0


def test_symmetry_tolerance_follows_dtype(dev):
    """A 5e-7 difference is rounding noise in float32 but a real asymmetry in float64."""
    coo = ([0, 1], [1, 0], [1.0, 1.0 + 5e-7], (2, 2), dev)
    assert CSRMatrix.from_coo(*coo, dtype=torch.float32).is_symmetric
    assert not CSRMatrix.from_coo(*coo, dtype=torch.float64).is_symmetric


@pytest.mark.parametrize("bad", [torch.float16, torch.int64, torch.complex64, np.float32])
def test_unsupported_dtypes_are_rejected(bad, dev):
    """Only float32/float64 values and int32/int64 indices are supported."""
    with pytest.raises(TypeError):
        CSRMatrix.from_coo([0], [0], [1], (1, 1), dev, dtype=bad)
    if bad is not torch.int64:
        with pytest.raises(TypeError):
            CSRMatrix.from_coo([0], [0], [1], (1, 1), dev, index_dtype=bad)


def test_construction_from_tensors(dev):
    """Tensors on the device, including ones that require grad, are accepted as input."""
    row, col = torch.tensor([1, 0], device=dev), torch.tensor([0, 1], device=dev)
    val = torch.tensor([2.0, 3.0], device=dev, requires_grad=True)
    a = CSRMatrix.from_coo(row, col, val, (2, 2), dev)
    assert_dense(a.to_dense(), np.array([[0, 3], [2, 0]], np.float32))
    assert not a.values.requires_grad


# ---------------------------------------------------------------------------
# Large sparse shapes and dense allocation guard


def test_large_shape_tiny_nnz_does_not_densify(dev):
    """Large dimensions with tiny nnz remain sparse until explicit densification."""
    row = np.array([0, 123, 999_999, 999_999, 500_000], np.int64)
    col = np.array([999_999, 4, 0, 999_998, 123], np.int64)
    val = np.arange(1, 6, dtype=np.float32)
    a = CSRMatrix.from_coo(row, col, val, shape=(1_000_000, 1_000_000), device=dev)
    assert a.shape == (1_000_000, 1_000_000)
    assert a.nnz == 5
    assert a.indptr_np.nbytes == 8 * 1_000_001
    assert a.indices_np.nbytes == 8 * 5
    assert a.values_np.nbytes == 4 * 5
    a.validate()


@pytest.mark.parametrize("max_elems", [0, 1, 3, 5])
def test_to_dense_guard_rejects_oversized_matrix(max_elems, dev):
    """to_dense raises ValueError when the element limit is exceeded."""
    a = make([(0, 0, 1)], (2, 3), dev)
    with pytest.raises(ValueError):
        a.to_dense(max_elems=max_elems)


def test_to_dense_guard_allows_exact_limit(dev):
    """to_dense permits a matrix whose element count equals max_elems."""
    a = make([(0, 0, 1)], (2, 3), dev)
    assert_dense(a.to_dense(max_elems=6), np.array([[1, 0, 0], [0, 0, 0]], np.float32))


# ---------------------------------------------------------------------------
# Input layout, values, aliasing, and immutability


def test_from_coo_accepts_strided_inputs(dev):
    """Non-contiguous COO inputs produce the same result as contiguous inputs."""
    row = np.array([0, 99, 1, 99, 1, 99])[::2]
    col = np.array([2, 99, 0, 99, 2, 99])[::2]
    val = np.array([4, 99, 5, 99, 6, 99], np.float64)[::2]
    a = CSRMatrix.from_coo(row, col, val, shape=(2, 3), device=dev)
    assert_dense(a.to_dense(), dense_oracle([(0, 2, 4), (1, 0, 5), (1, 2, 6)], (2, 3)))


@pytest.mark.parametrize(
    "wrap", [lambda x: x, lambda x: [x], lambda x: [[x]]], ids=["0d", "1d", "2d"]
)
def test_from_coo_flattens_inputs(wrap, dev):
    """Coordinates and values of any number of dimensions are flattened."""
    a = CSRMatrix.from_coo(*(np.array(wrap(x)) for x in (0, 1, 7)), shape=(1, 2), device=dev)
    assert_dense(a.to_dense(), np.array([[0, 7]], np.float32))


def test_constructor_copies_passed_in_arrays(dev):
    """Mutating constructor inputs cannot change the stored matrix."""
    ip = np.array([0, 1, 2], dtype=np.int32)
    ix = np.array([0, 1], dtype=np.int32)
    val = np.array([2, 3], dtype=np.float32)
    a = CSRMatrix(ip, ix, val, (2, 2), device=dev)
    ip[:] = 0
    ix[:] = 1
    val[:] = 99
    np.testing.assert_array_equal(a.indptr_np, [0, 1, 2])
    np.testing.assert_array_equal(a.indices_np, [0, 1])
    np.testing.assert_allclose(a.values_np, [2, 3], rtol=0, atol=0)


def test_numpy_properties_are_read_only(dev):
    """Arrays returned by *_np properties reject mutation; the matrix is unaffected."""
    a = make([(0, 0, 2), (1, 1, 3)], (2, 2), dev)
    original = a.to_dense().cpu().numpy().copy()
    for arr in (a.indptr_np, a.indices_np, a.values_np):
        with pytest.raises(ValueError):
            arr[0] = 1
    np.testing.assert_allclose(a.to_dense().cpu().numpy(), original, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Numerical edge cases and invalid values


def test_extreme_finite_values_are_preserved(dev):
    """Finite large and small values survive sparse storage without alteration."""
    raw = np.array([[1e20, 0], [0, 1e-20]], np.float32)
    a = csr_from_dense(raw, dev)
    np.testing.assert_array_equal(a.values_np, np.array([1e20, 1e-20], np.float32))
    assert_dense(a.to_dense(), raw)


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf], ids=["nan", "positive-infinity", "negative-infinity"]
)
def test_nonfinite_values_are_stored_without_silent_replacement(value, dev):
    """Nonfinite values are characterized rather than silently treated as zeros."""
    a = make([(0, 0, value)], (1, 1), dev)
    assert a.nnz == 1
    if np.isnan(value):
        assert np.isnan(a.values_np[0])
    else:
        assert a.values_np[0] == value


def test_zero_valued_entries_are_allowed_in_constructor(dev):
    """Explicit zero-valued entries are valid canonical CSR entries."""
    a = CSRMatrix([0, 1], [0], [0], (1, 1), device=dev)
    assert a.nnz == 1
    assert_dense(a.to_dense(), np.zeros((1, 1), np.float32))


def test_repr_includes_shape_and_nnz(dev):
    """The representation reports basic shape and sparsity metadata."""
    a = make([(0, 1, 2)], (2, 3), dev)
    rendered = repr(a)
    assert "shape=(2, 3)" in rendered
    assert "nnz=1" in rendered
    assert "density=" in rendered


# ---------------------------------------------------------------------------
# Realistic graph structures


def test_power_law_degree_graph_matches_scipy(dev):
    """A skewed-degree graph retains its structure and values against SciPy."""
    rng = np.random.default_rng(20261016)
    n = 4000
    edges = []
    # A few high-degree rows.
    for r in range(4):
        cols = rng.choice(n, size=1500, replace=False)
        edges.extend((r, int(c), float(r + 1)) for c in cols)
    # Most other rows have between one and three entries.
    for r in range(4, n):
        degree = int(rng.integers(1, 4))
        cols = rng.choice(n, size=degree, replace=False)
        edges.extend((r, int(c), float(r % 7 + 1)) for c in cols)
    row, col, val = zip(*edges)
    oracle = sp.coo_matrix((val, (row, col)), shape=(n, n)).tocsr()
    oracle.sum_duplicates()
    a = CSRMatrix.from_coo(row, col, val, shape=(n, n), device=dev)
    assert a.nnz == oracle.nnz
    assert_dense(a.to_dense(max_elems=n * n), oracle.toarray().astype(np.float32))


# ---------------------------------------------------------------------------
# Property-based tests: bounded, deterministic Hypothesis examples

bounded = settings(
    max_examples=100,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def entries(lo, hi):
    """Up to 35 (row, column, value) triples in an 8 x 8 matrix, repeats included."""
    index = st.integers(min_value=0, max_value=7)
    return st.lists(st.tuples(index, index, st.integers(min_value=lo, max_value=hi)), max_size=35)


SIZES = st.integers(min_value=0, max_value=8)


@bounded
@given(n_rows=SIZES, n_cols=SIZES, coo=entries(-5, 5))
def test_property_construction_and_transpose(n_rows, n_cols, coo, dev):
    """Any COO input gives a valid matrix and transpose that match dense accumulation."""
    coo = [(r, c, v) for r, c, v in coo if r < n_rows and c < n_cols]
    a = make(coo, (n_rows, n_cols), dev)
    expected = dense_oracle(coo, (n_rows, n_cols))
    a.validate()
    a.T.validate()
    assert_dense(a.to_dense(), expected)
    assert_dense(a.T.to_dense(), expected.T)
    assert a.T.T is a
    assert int(a.row_nnz.sum()) == a.nnz


@bounded
@given(n=SIZES, coo=entries(0, 5), fill=st.integers(min_value=-3, max_value=3))
def test_property_symmetric_matrices(n, coo, fill, dev):
    """Symmetric matrices are their own transpose, and stay symmetric when normalized."""
    coo = [(r, c, v) for r, c, v in coo if r < n and c < n]
    coo += [(c, r, v) for r, c, v in coo if r != c]
    a = make(coo, (n, n), dev)
    assert a.is_symmetric and a.T is a
    assert a.sym_normalize().is_symmetric
    expected = dense_oracle(coo, (n, n)) + fill * np.eye(n, dtype=np.float32)
    assert_dense(a.add_self_loops(fill=fill).to_dense(), expected)


# ---------------------------------------------------------------------------
# Value dtypes and boundary shapes


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_with_values_flattens_supported_input_dtype(dtype, dev):
    """with_values flattens value inputs and stores them as float32."""
    a = make([(0, 0, 1), (0, 1, 2)], (1, 2), dev)
    b = a.with_values(np.array([[3, 4]], dtype=dtype))
    assert b.values_np.dtype == np.float32
    np.testing.assert_allclose(b.values_np, [3, 4], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (1, 1), (1, 5), (5, 1)])
def test_transpose_boundary_shapes(shape, dev):
    """Transpose preserves the swapped shape even for empty and degenerate matrices."""
    a = CSRMatrix.from_coo([], [], shape=shape, device=dev)
    assert a.T.shape == (shape[1], shape[0])
    assert_dense(a.T.to_dense(), np.zeros((shape[1], shape[0]), np.float32))


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (1, 1)])
def test_self_loops_boundary_shapes(shape, dev):
    """Self-loop insertion handles empty square shapes and rejects rectangular shapes."""
    a = CSRMatrix.from_coo([], [], shape=shape, device=dev)
    if shape[0] == shape[1]:
        assert_dense(a.add_self_loops().to_dense(), np.eye(shape[0], dtype=np.float32))
    else:
        with pytest.raises(ValueError):
            a.add_self_loops()
