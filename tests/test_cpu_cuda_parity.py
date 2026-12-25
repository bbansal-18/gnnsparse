"""CUDA sparse kernels must agree with the CPU reference on identical inputs.

The per-device suites (test_spmm.py, test_gather_scatter.py) already run on CUDA
when it is available; this file adds direct CPU-vs-CUDA comparisons on larger,
skewed inputs where the GPU launch configuration matters (many rows, F that is
not a multiple of 32, hot rows with many duplicates).
"""

import numpy as np
import pytest
import torch
from reference import to_idx

from gnnsparse import CSRMatrix
from gnnsparse.ops import gather, scatter_add, spmm

pytestmark = pytest.mark.cuda
CUDA, CPU = "cuda", "cpu"

FS = [1, 7, 32, 33, 64, 100, 257]


def _power_law_csr(n, nnz, seed, device):
    rng = np.random.default_rng(seed)
    rows = np.minimum(rng.zipf(1.6, nnz) - 1, n - 1)  # a few very long rows
    cols = rng.integers(0, n, nnz)
    vals = rng.standard_normal(nnz).astype(np.float32)
    return CSRMatrix.from_coo(rows, cols, vals, (n, n), device)


@pytest.mark.parametrize("F", FS)
def test_spmm_parity(F):
    n, nnz = 5_000, 60_000
    X = np.random.default_rng(1).standard_normal((n, F)).astype(np.float32)
    got = spmm(_power_law_csr(n, nnz, 0, CUDA), torch.tensor(X, device=CUDA)).cpu().numpy()
    ref = spmm(_power_law_csr(n, nnz, 0, CPU), torch.tensor(X, device=CPU)).cpu().numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-3)


# The CUDA spmm sends rows with more than 256 nonzeros to a separate block-per-row
# kernel and processes features in 64-wide tiles; probe both boundaries.
@pytest.mark.parametrize("row_len", [1, 3, 31, 32, 33, 255, 256, 257, 511, 2048 + 7, 5000])
@pytest.mark.parametrize("F", [1, 63, 64, 65, 129])
def test_spmm_row_length_and_tile_boundaries(row_len, F):
    rng = np.random.default_rng(row_len * 1000 + F)
    n_cols = 6000
    rows = np.repeat(np.arange(4), [row_len, 0, row_len // 2 + 1, 2])  # long, empty, mid, short
    cols = np.concatenate(
        [rng.choice(n_cols, k, replace=False) for k in (row_len, 0, row_len // 2 + 1, 2)]
    )
    vals = rng.standard_normal(rows.size).astype(np.float32)
    X = rng.standard_normal((n_cols, F)).astype(np.float32)
    got = (
        spmm(CSRMatrix.from_coo(rows, cols, vals, (4, n_cols), CUDA), torch.tensor(X, device=CUDA))
        .cpu()
        .numpy()
    )
    S = CSRMatrix.from_coo(rows, cols, vals, (4, n_cols), CPU).to_scipy().astype(np.float64)
    exp = S @ X.astype(np.float64)
    bound = 4 * (row_len + 2) * np.finfo(np.float32).eps * (abs(S) @ np.abs(X.astype(np.float64)))
    assert np.all(np.abs(got - exp) <= bound + 1e-30)
    assert np.all(got[1] == 0)


def test_spmm_hub_rows_mixed_with_short_rows():
    # A few rows long enough for the block kernel, among thousands of short ones.
    rng = np.random.default_rng(11)
    n = 20_000
    hub_rows = np.repeat(rng.choice(n, 20, replace=False), 3_000)
    rows = np.concatenate([hub_rows, rng.integers(0, n, 100_000)])
    cols = rng.integers(0, n, rows.size)
    vals = rng.standard_normal(rows.size).astype(np.float32)
    X = rng.standard_normal((n, 64)).astype(np.float32)
    got = (
        spmm(CSRMatrix.from_coo(rows, cols, vals, (n, n), CUDA), torch.tensor(X, device=CUDA))
        .cpu()
        .numpy()
    )
    ref = (
        spmm(CSRMatrix.from_coo(rows, cols, vals, (n, n), CPU), torch.tensor(X, device=CPU))
        .cpu()
        .numpy()
    )
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-3)


def test_spmm_cuda_error_no_worse_than_sequential_cpu():
    # CUDA splits each row into several partial sums; on long rows that should
    # be at least as accurate as the CPU's single running sum.
    rng = np.random.default_rng(12)
    n = 4_000
    rows = np.repeat(np.arange(200), 2_000)
    cols = rng.integers(0, n, rows.size)
    vals = rng.random(rows.size).astype(np.float32)  # positive: no cancellation
    X = rng.random((n, 64)).astype(np.float32)
    A_cuda = CSRMatrix.from_coo(rows, cols, vals, (n, n), CUDA)
    A_cpu = CSRMatrix.from_coo(rows, cols, vals, (n, n), CPU)
    exp = A_cpu.to_scipy().astype(np.float64) @ X.astype(np.float64)

    def err(got):
        return np.max(np.abs(got - exp)) / np.max(np.abs(exp))

    e_cuda = err(spmm(A_cuda, torch.tensor(X, device=CUDA)).cpu().numpy())
    e_cpu = err(spmm(A_cpu, torch.tensor(X, device=CPU)).cpu().numpy())
    assert e_cuda <= e_cpu, (e_cuda, e_cpu)


def test_spmm_identical_rows_give_identical_results():
    # Summation order depends only on a row's own nonzeros, not where it sits.
    rng = np.random.default_rng(13)
    n_cols, F = 3_000, 70
    for k in (40, 300, 2_500):  # short and long rows
        cols = rng.choice(n_cols, k, replace=False)
        vals = rng.standard_normal(k).astype(np.float32)
        rows = np.repeat([0, 5, 9], k)
        A = CSRMatrix.from_coo(rows, np.tile(cols, 3), np.tile(vals, 3), (10, n_cols), CUDA)
        X = torch.tensor(rng.standard_normal((n_cols, F)).astype(np.float32), device=CUDA)
        got = spmm(A, X).cpu().numpy()
        np.testing.assert_array_equal(got[0], got[5])
        np.testing.assert_array_equal(got[0], got[9])


def test_spmm_many_rows_exceeds_one_grid():
    # > 65535 * 8 rows forces the grid-stride loop over rows.
    n, F = 600_000, 3
    A_np = (np.arange(n), (np.arange(n) * 7) % n, np.ones(n, np.float32))
    X = np.random.default_rng(2).standard_normal((n, F)).astype(np.float32)
    got = spmm(CSRMatrix.from_coo(*A_np, (n, n), CUDA), torch.tensor(X, device=CUDA)).cpu().numpy()
    np.testing.assert_array_equal(got, X[(np.arange(n) * 7) % n])


def test_spmm_cuda_is_deterministic():
    A = _power_law_csr(3_000, 50_000, 3, CUDA)
    X = torch.tensor(
        np.random.default_rng(3).standard_normal((3_000, 65)).astype(np.float32), device=CUDA
    )
    np.testing.assert_array_equal(spmm(A, X).cpu().numpy(), spmm(A, X).cpu().numpy())


@pytest.mark.parametrize("F", FS)
def test_gather_parity(F):
    rng = np.random.default_rng(4)
    N, M = 2_000, 50_000
    X = rng.standard_normal((N, F)).astype(np.float32)
    ix = rng.integers(0, N, M)
    got = gather(torch.tensor(X, device=CUDA), to_idx(ix, CUDA)).cpu().numpy()
    np.testing.assert_array_equal(got, X[ix])


@pytest.mark.parametrize("F", FS)
def test_scatter_add_parity(F):
    rng = np.random.default_rng(5)
    N, M = 1_000, 50_000
    S = rng.standard_normal((M, F)).astype(np.float32)
    ix = np.minimum(rng.zipf(1.5, M) - 1, N - 1)  # heavy duplicates
    got = scatter_add(torch.tensor(S, device=CUDA), to_idx(ix, CUDA), N).cpu().numpy()
    ref = scatter_add(torch.tensor(S, device=CPU), to_idx(ix, CPU), N).cpu().numpy()
    # atomicAdd order differs from the serial CPU loop; allow float reordering error.
    np.testing.assert_allclose(got, ref, rtol=1e-3, atol=5e-2)


def test_scatter_add_accumulates_into_out():
    rng = np.random.default_rng(6)
    S = rng.standard_normal((100, 5)).astype(np.float32)
    ix = rng.integers(0, 10, 100)
    base = rng.standard_normal((10, 5)).astype(np.float32)
    out = torch.tensor(base, device=CUDA)
    scatter_add(torch.tensor(S, device=CUDA), to_idx(ix, CUDA), 10, out=out)
    expect = base.copy()
    np.add.at(expect, ix, S)
    np.testing.assert_allclose(out.cpu().numpy(), expect, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_every_dtype_combination(dtype, index_dtype):
    """Each kernel is compiled four times; long and short rows, F across a tile boundary."""
    rng = np.random.default_rng(14)
    n = 500
    rows = np.concatenate([np.repeat([3, 77], 400), rng.integers(0, n, 2_000)])
    coo = (rows, rng.integers(0, n, rows.size), rng.standard_normal(rows.size), (n, n))
    X = torch.randn(n, 70, dtype=dtype)
    idx = torch.randint(0, n, (3_000,), dtype=index_dtype)
    src = torch.randn(3_000, 70, dtype=dtype)
    got, ref = [], []
    for device, res in ((CUDA, got), (CPU, ref)):
        A = CSRMatrix.from_coo(*coo, device, dtype, index_dtype)
        i = idx.to(device)
        res += [spmm(A, X.to(device)), gather(X.to(device), i), scatter_add(src.to(device), i, n)]
    tol = 1e4 * torch.finfo(dtype).eps
    for g, r in zip(got, ref):
        assert g.dtype == dtype
        torch.testing.assert_close(g.cpu(), r, rtol=tol, atol=tol)


def test_deterministic_mode_rejects_only_scatter_add():
    """torch.use_deterministic_algorithms(True) must not be ignored silently."""
    A = _power_law_csr(50, 300, 15, CUDA)
    X, idx = torch.ones(50, 3, device=CUDA), torch.zeros(50, dtype=torch.int64, device=CUDA)
    torch.use_deterministic_algorithms(True)
    try:
        spmm(A, X)
        gather(X, idx)
        with pytest.raises(RuntimeError, match="deterministic"):
            scatter_add(X, idx, 50)
    finally:
        torch.use_deterministic_algorithms(False)


def test_ops_run_in_order_on_the_current_stream():
    """The kernels must queue behind earlier work on PyTorch's current stream."""
    A = CSRMatrix.from_coo(np.arange(100), np.arange(100), shape=(100, 100), device=CUDA)
    stream = torch.cuda.Stream()
    M = torch.randn(3_000, 3_000, device=CUDA)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        X = torch.zeros(100, 4, device=CUDA)
        for _ in range(20):  # keep the stream busy so that running early would read zeros
            M = M @ M / 3_000
        X += 1 + 0 * M[:100, :4].nan_to_num(0, 0, 0)
        Y = spmm(A, X)
    stream.synchronize()
    assert torch.equal(Y, torch.ones_like(Y))
