"""Test helpers and oracles that share no code with the kernels under test.

Accuracy is judged with the standard dot-product rounding bound
      |err_il| <= slack * (k + 2) * eps * sum_j |A_ij| |X_jl|   (+ an underflow term)
where k is the most entries stored in any row and eps belongs to the dtype under test. It
holds for any summation order, with or without FMA, so it is fair to threaded and GPU
kernels.
"""

import numpy as np
import torch

from gnnsparse import CSRMatrix


class _DType:
    """The value dtype under test; the `value_dtype` fixture sets it."""

    def __init__(self):
        self.set(torch.float32)

    def set(self, dtype):
        self.torch = dtype
        self.np = {torch.float32: np.float32, torch.float64: np.float64}[dtype]
        self.info = np.finfo(self.np)

    @property
    def tol(self):
        """Loose tolerance for small well-conditioned sums (about 1e-4 in float32)."""
        return dict(rtol=1e3 * float(self.info.eps), atol=1e3 * float(self.info.eps))

    @property
    def loose(self):
        """For long sums into one entry, where thousands of rounding errors add up."""
        return dict(rtol=1e4 * float(self.info.eps), atol=1e5 * float(self.info.eps))


DT = _DType()


# ------------------------------------------------------------------ inputs in the current dtype
def to_t(x, dev):
    """A tensor that never shares memory with `x`."""
    return torch.tensor(np.asarray(x), dtype=DT.torch, device=dev)


def to_idx(x, dev, dtype=torch.int64):
    return torch.tensor(np.asarray(x), dtype=dtype, device=dev)


def to_np(t):
    return t.detach().cpu().numpy()


def randn(rng, *shape):
    return rng.standard_normal(shape).astype(DT.np)


def from_coo(*args, **kwargs):
    return CSRMatrix.from_coo(*args, **{"dtype": DT.torch, **kwargs})


def from_dense(*args, **kwargs):
    return CSRMatrix.from_dense(*args, **{"dtype": DT.torch, **kwargs})


def from_scipy(*args, **kwargs):
    return CSRMatrix.from_scipy(*args, **{"dtype": DT.torch, **kwargs})


def rand_csr(rng, n_rows, n_cols, nnz, dev):
    row, col = rng.integers(0, max(n_rows, 1), nnz), rng.integers(0, max(n_cols, 1), nnz)
    return from_coo(row, col, randn(rng, nnz), (n_rows, n_cols), dev)


def power_law_csr(rng, n, dev, alpha=1.3):
    deg = np.minimum((rng.pareto(alpha, n) + 1).astype(np.int64), n)
    row = np.repeat(np.arange(n), deg)
    return from_coo(row, rng.integers(0, n, row.size), randn(rng, row.size), (n, n), dev)


def max_row_nnz(A):
    return int(A.row_nnz.max()) if (A.n_rows and A.nnz) else 0


# ------------------------------------------------------------------ oracles
def loop_oracle(A, X):
    """Naive float64 loop over stored entries. Returns (expected, sum|A||X|, k)."""
    ip, ix, v = A.indptr_np, A.indices_np, A.values_np
    X64 = np.asarray(X, dtype=np.float64)
    exp = np.zeros((A.n_rows, X64.shape[1]))
    ap = np.zeros_like(exp)
    with np.errstate(all="ignore"):
        for i in range(A.n_rows):
            for k in range(ip[i], ip[i + 1]):
                a = float(v[k])
                exp[i] += a * X64[ix[k]]
                ap[i] += abs(a) * np.abs(X64[ix[k]])
    return exp, ap, max_row_nnz(A)


def scipy_oracle(A, X):
    S = A.to_scipy().astype(np.float64)
    X64 = np.asarray(X, dtype=np.float64)
    return S @ X64, abs(S) @ np.abs(X64), max_row_nnz(A)


def torch_oracle(A, X):
    """PyTorch's own sparse CSR product, in float64."""
    S = torch.sparse_csr_tensor(
        torch.tensor(A.indptr_np, dtype=torch.int64),
        torch.tensor(A.indices_np, dtype=torch.int64),
        torch.tensor(A.values_np, dtype=torch.float64),
        size=A.shape,
        check_invariants=True,
    )
    return torch.sparse.mm(S, torch.tensor(np.asarray(X), dtype=torch.float64)).numpy()


def scatter_oracle(S, ix, N):
    """Naive float64 loop: independent of NumPy's fancy-index accumulation."""
    out = np.zeros((N, S.shape[1]), dtype=np.float64)
    for i, j in enumerate(ix):
        out[j] += S[i].astype(np.float64)
    return out


# ------------------------------------------------------------------ comparisons
def assert_close(got, exp, abs_prod, k, slack=2.0):
    """Elementwise dot-product error bound (finite data only)."""
    got = np.asarray(got, dtype=np.float64)
    assert got.shape == exp.shape, (got.shape, exp.shape)
    tol = slack * (k + 2) * (float(DT.info.eps) * abs_prod + float(DT.info.smallest_subnormal))
    err = np.abs(got - exp)
    assert np.all(err <= tol), (
        f"max error {np.nanmax(err):.3e}; worst error/bound ratio {np.nanmax(err / tol):.2f}"
    )


def assert_special_equal(got, exp):
    """NaN pattern and infinities (with sign) must match exactly; finite values closely."""
    got, exp = np.asarray(got, np.float64), np.asarray(exp, np.float64)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp))
    inf_mask = np.isinf(exp)
    np.testing.assert_array_equal(got[inf_mask], exp[inf_mask])
    finite = np.isfinite(exp)
    np.testing.assert_allclose(got[finite], exp[finite], **DT.tol)
