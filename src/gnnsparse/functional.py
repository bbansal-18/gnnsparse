"""Public ops: like gnnsparse.ops, but always returning a new tensor (no `out=`).

Gradient rules are not implemented yet. Until they are, passing a tensor that requires
grad raises an error rather than silently dropping its gradient.
"""

from __future__ import annotations

from torch import Tensor

from . import ops
from .csr import CSRMatrix


def spmm(A: CSRMatrix, X: Tensor) -> Tensor:
    """A @ X for a CSR matrix A of shape (n_rows, n_cols) and a dense X of shape (n_cols, F)."""
    return ops.spmm(A, X)


def gather(X: Tensor, idx: Tensor, check: bool = True) -> Tensor:
    """out[i, :] = X[idx[i], :]. `check=False` skips the index range check."""
    return ops.gather(X, idx, check=check)


def scatter_add(src: Tensor, idx: Tensor, dim_size: int, check: bool = True) -> Tensor:
    """out[idx[i], :] += src[i, :] into zeros of shape (dim_size, F); duplicates are summed."""
    return ops.scatter_add(src, idx, dim_size, check=check)
