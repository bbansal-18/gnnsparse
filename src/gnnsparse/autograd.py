"""Gradient rules for the sparse ops, run by PyTorch's autograd engine.

All three ops are linear in their dense input, so each backward pass applies the transpose:

    Y = A X                      dX   = A^T dY
    out = X[idx]                 dX   = scatter_add(dOut, idx, N)
    out = scatter_add(src, idx)  dSrc = dOut[idx]

Backward passes call the differentiable functions below, so higher-order gradients work.
The matrix A is a constant: there is no gradient for A.values.
"""

from __future__ import annotations

import torch
from torch.autograd import Function

from . import ops


class _SpMM(Function):
    @staticmethod
    def forward(X, A):
        return ops.spmm(A, X)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, ctx.A = inputs

    @staticmethod
    def backward(ctx, grad):
        return spmm(ctx.A.T, grad), None


class _Gather(Function):
    @staticmethod
    def forward(X, idx, check):
        return ops.gather(X, idx, check=check)

    @staticmethod
    def setup_context(ctx, inputs, output):
        X, idx, _ = inputs
        ctx.n = X.shape[0]
        ctx.save_for_backward(idx)  # also makes autograd reject an idx modified in between

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        return scatter_add(grad, idx, ctx.n, check=False), None, None


class _ScatterAdd(Function):
    @staticmethod
    def forward(src, idx, dim_size, check):
        return ops.scatter_add(src, idx, dim_size, check=check)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[1])

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        return gather(grad, idx, check=False), None, None, None


def spmm(A, X: torch.Tensor) -> torch.Tensor:
    return _SpMM.apply(X, A)


def gather(X: torch.Tensor, idx: torch.Tensor, check: bool = True) -> torch.Tensor:
    return _Gather.apply(X, idx, check)


def scatter_add(
    src: torch.Tensor, idx: torch.Tensor, dim_size: int, check: bool = True
) -> torch.Tensor:
    return _ScatterAdd.apply(src, idx, dim_size, check)
