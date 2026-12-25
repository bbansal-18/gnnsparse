"""Public differentiable ops. For `out=` buffers without gradients, see gnnsparse.ops."""

from __future__ import annotations

from torch import Tensor

from . import autograd
from .csr import CSRMatrix


def spmm(A: CSRMatrix, X: Tensor) -> Tensor:
    """A @ X for a CSR matrix A of shape (n_rows, n_cols) and a dense X of shape (n_cols, F).

    Differentiable in X. A is treated as a constant.
    """
    return autograd.spmm(A, X)


def gather(X: Tensor, idx: Tensor, check: bool = True) -> Tensor:
    """out[i, :] = X[idx[i], :]. Differentiable in X.

    `check=False` skips the index range check; out-of-range indices are then undefined
    behavior.
    """
    return autograd.gather(X, idx, check)


def scatter_add(src: Tensor, idx: Tensor, dim_size: int, check: bool = True) -> Tensor:
    """out[idx[i], :] += src[i, :] into zeros of shape (dim_size, F). Differentiable in src.

    Duplicate indices are summed. `check=False` skips the index range check; out-of-range
    indices are then undefined behavior.
    """
    return autograd.scatter_add(src, idx, dim_size, check)
