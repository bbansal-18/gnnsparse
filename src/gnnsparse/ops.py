"""Raw sparse ops: argument checks around the compiled kernels, with optional `out=`.

These ops do not record gradients. They raise if an input requires grad while grad mode is
on, so a gradient is never dropped silently.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from . import _C
from .csr import CSRMatrix

_FLOAT_DTYPES = (torch.float32, torch.float64)
_INDEX_DTYPES = (torch.int32, torch.int64)


# ------------------------------------------------------------------ argument checks
def _check_device(device: torch.device) -> None:
    if device.type != "cpu" and not (device.type == "cuda" and _C.has_cuda):
        hint = "; reinstall it where nvcc is available" if device.type == "cuda" else ""
        raise NotImplementedError(
            f"this build of gnnsparse has no kernels for device '{device}'{hint}"
        )


def _check_no_grad(**tensors: Optional[Tensor]) -> None:
    if not torch.is_grad_enabled():
        return
    for name, t in tensors.items():
        if t is not None and t.requires_grad:
            raise RuntimeError(
                f"{name} requires grad, but gnnsparse.ops does not record gradients; "
                "use the function of the same name in gnnsparse, or detach the input"
            )


def _check_matrix(t, name: str) -> None:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.layout != torch.strided:
        raise TypeError(f"{name} must be a dense (strided) tensor, got layout {t.layout}")
    if t.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must be float32 or float64, got {t.dtype}")
    if t.dim() != 2:
        raise ValueError(f"{name} must be 2-D; got shape {tuple(t.shape)}")


def _check_index(idx, device: torch.device) -> None:
    if not isinstance(idx, Tensor):
        raise TypeError(f"idx must be a torch.Tensor, got {type(idx).__name__}")
    if idx.layout != torch.strided or idx.dtype not in _INDEX_DTYPES:
        raise TypeError(f"idx must be a dense int32 or int64 tensor, got {idx.dtype}")
    if idx.dim() != 1:
        raise ValueError(f"idx must be 1-D; got shape {tuple(idx.shape)}")
    if idx.device != device:
        raise ValueError(f"idx is on {idx.device} but the data is on {device}")


def _check_index_range(idx: Tensor, bound: int) -> None:
    if idx.numel() == 0:
        return
    lo, hi = torch.stack(torch.aminmax(idx)).tolist()  # one transfer from a GPU, not two
    if lo < 0 or hi >= bound:
        raise ValueError(f"idx out of range [0, {bound}): min={lo}, max={hi}")


def _overlaps(a: Tensor, b: Tensor) -> bool:
    """Whether the address ranges spanned by two strided tensors intersect."""
    if a.numel() == 0 or b.numel() == 0:
        return False

    def span(t):
        last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        return t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size()

    (a0, a1), (b0, b1) = span(a), span(b)
    return a0 < b1 and b0 < a1


def _check_out(out, shape, like: Tensor, **inputs: Tensor) -> None:
    _check_matrix(out, "out")
    if tuple(out.shape) != tuple(shape):
        raise ValueError(f"out must have shape {tuple(shape)}; got {tuple(out.shape)}")
    if out.device != like.device:
        raise ValueError(f"out is on {out.device} but the inputs are on {like.device}")
    if out.dtype != like.dtype:
        raise TypeError(f"out must have dtype {like.dtype}, got {out.dtype}")
    if not out.is_contiguous() or out.is_neg():
        raise ValueError("out must be contiguous")
    for name, t in inputs.items():
        if _overlaps(out, t):
            raise ValueError(f"out must not share memory with {name}")


def _plain(t: Tensor) -> Tensor:
    """A contiguous tensor whose memory holds its actual values (no lazy negation)."""
    return t.contiguous().resolve_neg()


# ------------------------------------------------------------------ ops
def spmm(A: CSRMatrix, X: Tensor, out: Optional[Tensor] = None) -> Tensor:
    """out = A @ X.   A: (n_rows, n_cols) CSR,  X: (n_cols, F)  ->  out: (n_rows, F).

    `out`, if given, is fully overwritten (it need not be zeroed) and returned.
    """
    if not isinstance(A, CSRMatrix):
        raise TypeError(f"A must be a CSRMatrix, got {type(A).__name__}")
    _check_matrix(X, "X")
    if X.shape[0] != A.n_cols:
        raise ValueError(f"shape mismatch: A is {A.shape} but X has {X.shape[0]} rows")
    if X.device != A.device:
        raise ValueError(f"A is on {A.device} but X is on {X.device}")
    if X.dtype != A.dtype:
        raise TypeError(f"A has dtype {A.dtype} but X has {X.dtype}")
    _check_device(A.device)
    if out is not None:
        _check_out(out, (A.n_rows, X.shape[1]), X, X=X, A=A.values)
    _check_no_grad(X=X, out=out)
    return _C.spmm(A.indptr, A.indices, A.values, _plain(X), out)


def gather(X: Tensor, idx: Tensor, out: Optional[Tensor] = None, check: bool = True) -> Tensor:
    """out[i, :] = X[idx[i], :].   X: (N, F), idx: (M,)  ->  out: (M, F).

    `check=False` skips the index range check; an out-of-range index is then undefined
    behavior (it reads arbitrary memory).
    """
    _check_matrix(X, "X")
    _check_index(idx, X.device)
    _check_device(X.device)
    if check:
        _check_index_range(idx, X.shape[0])
    if out is not None:
        _check_out(out, (idx.shape[0], X.shape[1]), X, X=X, idx=idx)
    _check_no_grad(X=X, out=out)
    return _C.gather(_plain(X), idx.contiguous(), out)


def scatter_add(
    src: Tensor, idx: Tensor, dim_size: int, out: Optional[Tensor] = None, check: bool = True
) -> Tensor:
    """out[idx[i], :] += src[i, :].   src: (M, F), idx: (M,)  ->  out: (dim_size, F).

    If `out` is None the result starts from zeros; otherwise it is accumulated into `out`.
    Duplicate indices are summed. `check=False` skips the index range check; an
    out-of-range index is then undefined behavior (it writes to arbitrary memory).
    """
    _check_matrix(src, "src")
    if isinstance(dim_size, bool) or not isinstance(dim_size, (int, np.integer)):
        raise TypeError(f"dim_size must be an int, got {type(dim_size).__name__}")
    dim_size = int(dim_size)
    if dim_size < 0:
        raise ValueError("dim_size must be non-negative")
    _check_index(idx, src.device)
    if idx.shape[0] != src.shape[0]:
        raise ValueError(f"idx has {idx.shape[0]} entries but src has {src.shape[0]} rows")
    _check_device(src.device)
    if check:
        _check_index_range(idx, dim_size)
    if out is not None:
        _check_out(out, (dim_size, src.shape[1]), src, src=src, idx=idx)
    _check_no_grad(src=src, out=out)
    return _C.scatter_add(_plain(src), idx.contiguous(), dim_size, out)
