"""CSR sparse kernels (SpMM, gather, scatter-add) for PyTorch tensors."""

import torch  # noqa: F401  (must load before the extension, which links against it)

from . import ops
from .csr import CSRMatrix
from .functional import gather, scatter_add, spmm

__version__ = "0.1.0.dev0"
__all__ = ["CSRMatrix", "gather", "ops", "scatter_add", "spmm"]
