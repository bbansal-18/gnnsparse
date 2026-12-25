"""CSR sparse matrix: canonical structure on the host, tensors created per device on demand.

Conventions
-----------
* A CSRMatrix is canonical: column indices strictly increase within each row, so there are
  no duplicate entries. Duplicates are summed at construction.
* Values are float32 unless `dtype=torch.float64` is given. Input arrays are converted; the
  dtype is never inferred from them.
* Indices are int64 unless `index_dtype=torch.int32` is given, which halves index memory.
* Treat instances as immutable. Use with_values() to get a copy with new values.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

_VALUE_DTYPES = {torch.float32: np.float32, torch.float64: np.float64}
_INDEX_DTYPES = {torch.int32: np.int32, torch.int64: np.int64}


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().resolve_neg().numpy()
    return np.asarray(x)


def _index_array(x, name: str) -> np.ndarray:
    """Integer input -> int64 array. Floats are rejected instead of being truncated."""
    x = _to_numpy(x)
    if x.size == 0:
        return np.zeros(x.shape, dtype=np.int64)  # [] has a float dtype in NumPy
    if x.dtype.kind not in "iu":
        raise TypeError(f"{name} must be integers, got {x.dtype}")
    if x.dtype == np.uint64 and x.max() > np.iinfo(np.int64).max:
        raise ValueError(f"{name} does not fit in int64")
    return x.astype(np.int64)


def _resolve_device(device) -> torch.device:
    """Give "cuda" an explicit index so it compares equal to the device of a tensor on it."""
    device = torch.device("cpu" if device is None else device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _inv_sqrt(d: np.ndarray) -> np.ndarray:
    """1/sqrt(d) where d > 0, else 0 (isolated or non-positive-sum nodes contribute nothing)."""
    d = np.asarray(d, dtype=np.float64)
    out = np.zeros_like(d)
    pos = d > 0
    out[pos] = 1.0 / np.sqrt(d[pos])
    return out


class CSRMatrix:
    def __init__(
        self,
        indptr,
        indices,
        values,
        shape,
        device=None,
        dtype: torch.dtype = torch.float32,
        index_dtype: torch.dtype = torch.int64,
        validate: bool = True,
    ):
        if dtype not in _VALUE_DTYPES:
            raise TypeError(f"dtype must be torch.float32 or torch.float64, got {dtype}")
        if index_dtype not in _INDEX_DTYPES:
            raise TypeError(f"index_dtype must be torch.int32 or torch.int64, got {index_dtype}")
        self.shape: Tuple[int, int] = (int(shape[0]), int(shape[1]))
        self.device = _resolve_device(device)
        self.dtype = dtype
        self.index_dtype = index_dtype

        indptr, indices = _index_array(indptr, "indptr"), _index_array(indices, "indices")
        limit = np.iinfo(_INDEX_DTYPES[index_dtype]).max
        if max(*self.shape, indices.size) > limit:
            raise ValueError(f"shape {self.shape} with nnz={indices.size} needs int64 indices")
        self._indptr = np.array(indptr, dtype=_INDEX_DTYPES[index_dtype], order="C")
        self._indices = np.array(indices, dtype=_INDEX_DTYPES[index_dtype], order="C")
        self._values = np.array(_to_numpy(values), dtype=_VALUE_DTYPES[dtype], order="C")
        for arr in (self._indptr, self._indices, self._values):
            arr.flags.writeable = False
        self._dev_cache: dict = {}
        self._T: Optional["CSRMatrix"] = None
        self._symmetric: Optional[bool] = None
        if validate:
            self.validate()

    def _like(self, indptr, indices, values, shape) -> "CSRMatrix":
        """Internal: a matrix from already canonical arrays, with this one's settings."""
        return CSRMatrix(
            indptr,
            indices,
            values,
            shape,
            self.device,
            self.dtype,
            self.index_dtype,
            validate=False,
        )

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_coo(
        cls,
        row,
        col,
        val=None,
        shape=None,
        device=None,
        dtype: torch.dtype = torch.float32,
        index_dtype: torch.dtype = torch.int64,
        sum_duplicates: bool = True,
    ) -> "CSRMatrix":
        """Build from (row, col, value) triples in any order. `val` defaults to ones."""
        row = _index_array(row, "row").ravel()
        col = _index_array(col, "col").ravel()
        if row.shape != col.shape:
            raise ValueError("row and col must have the same length")
        val = (
            np.ones(row.shape, dtype=np.float64)
            if val is None
            else _to_numpy(val).astype(np.float64).ravel()
        )
        if val.shape != row.shape:
            raise ValueError("val must have the same length as row/col")

        if shape is None:
            shape = (int(row.max()) + 1 if row.size else 0, int(col.max()) + 1 if col.size else 0)
        n_rows, n_cols = int(shape[0]), int(shape[1])
        if n_rows < 0 or n_cols < 0:
            raise ValueError("shape must be non-negative")
        if row.size:
            if row.min() < 0 or row.max() >= n_rows:
                raise ValueError("row index out of range")
            if col.min() < 0 or col.max() >= n_cols:
                raise ValueError("col index out of range")

        order = np.lexsort((col, row))  # by row, then col
        row, col, val = row[order], col[order], val[order]

        if row.size > 1:
            dup = (row[1:] == row[:-1]) & (col[1:] == col[:-1])
            if dup.any():
                if not sum_duplicates:
                    raise ValueError("duplicate (row, col) entries")
                starts = np.flatnonzero(np.concatenate(([True], ~dup)))
                val = np.add.reduceat(val, starts)
                row, col = row[starts], col[starts]

        indptr = np.zeros(n_rows + 1, dtype=np.int64)
        indptr[1:] = np.cumsum(np.bincount(row, minlength=n_rows))
        shape = (n_rows, n_cols)
        return cls(indptr, col, val, shape, device, dtype, index_dtype, validate=False)

    @classmethod
    def from_scipy(
        cls,
        sp_matrix,
        device=None,
        dtype: torch.dtype = torch.float32,
        index_dtype: torch.dtype = torch.int64,
    ) -> "CSRMatrix":
        m = sp_matrix.tocsr().copy()
        m.sum_duplicates()
        m.sort_indices()
        return cls(m.indptr, m.indices, m.data, m.shape, device, dtype, index_dtype)

    @classmethod
    def from_dense(
        cls,
        arr,
        device=None,
        dtype: torch.dtype = torch.float32,
        index_dtype: torch.dtype = torch.int64,
    ) -> "CSRMatrix":
        """Build from a 2-D array or tensor, storing its nonzero entries."""
        arr = _to_numpy(arr)
        if arr.ndim != 2:
            raise ValueError("from_dense expects a 2D array")
        row, col = np.nonzero(arr)
        return cls.from_coo(row, col, arr[row, col], arr.shape, device, dtype, index_dtype)

    # ------------------------------------------------------------------ inspection
    @property
    def n_rows(self) -> int:
        return self.shape[0]

    @property
    def n_cols(self) -> int:
        return self.shape[1]

    @property
    def nnz(self) -> int:
        return int(self._indices.shape[0])

    @property
    def density(self) -> float:
        total = self.n_rows * self.n_cols
        return self.nnz / total if total else 0.0

    @property
    def indptr_np(self) -> np.ndarray:
        return self._indptr

    @property
    def indices_np(self) -> np.ndarray:
        return self._indices

    @property
    def values_np(self) -> np.ndarray:
        return self._values

    @property
    def row_nnz(self) -> np.ndarray:
        """Entries per row (degree distribution; useful for load-balance analysis)."""
        return np.diff(self._indptr)

    def _row_ids(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_rows, dtype=np.int64), self.row_nnz)

    def __repr__(self) -> str:
        return (
            f"CSRMatrix(shape={self.shape}, nnz={self.nnz}, "
            f"density={self.density:.2e}, device={self.device}, dtype={self.dtype})"
        )

    def validate(self) -> None:
        """Raise ValueError unless the structure is a valid canonical CSR."""
        n_rows, n_cols = self.shape
        ip, ix = self._indptr, self._indices
        if ip.shape != (n_rows + 1,):
            raise ValueError(f"indptr must have length n_rows+1={n_rows + 1}")
        if self._values.shape != ix.shape:
            raise ValueError("indices and values must have the same length")
        if ip[0] != 0 or ip[-1] != ix.shape[0]:
            raise ValueError("indptr must start at 0 and end at nnz")
        if np.any(np.diff(ip) < 0):
            raise ValueError("indptr must be non-decreasing")
        nnz = ix.shape[0]
        if nnz == 0:
            return
        if ix.min() < 0 or ix.max() >= n_cols:
            raise ValueError("column index out of range")
        if nnz > 1:
            ok = np.diff(ix) > 0
            # pairs that straddle a row boundary are exempt
            starts = ip[1:-1]
            starts = starts[(starts > 0) & (starts < nnz)]
            ok[starts - 1] = True
            if not ok.all():
                raise ValueError("column indices must be strictly increasing within each row")

    # ------------------------------------------------------------------ device tensors
    def _dev(self, name: str) -> torch.Tensor:
        t = self._dev_cache.get(name)
        if t is None:
            t = torch.tensor(getattr(self, "_" + name), device=self.device)
            self._dev_cache[name] = t
        return t

    @property
    def indptr(self) -> torch.Tensor:
        return self._dev("indptr")

    @property
    def indices(self) -> torch.Tensor:
        return self._dev("indices")

    @property
    def values(self) -> torch.Tensor:
        return self._dev("values")

    def to(self, device=None, dtype: Optional[torch.dtype] = None) -> "CSRMatrix":
        """A copy on another device and/or with another value dtype."""
        return CSRMatrix(
            self._indptr,
            self._indices,
            self._values,
            self.shape,
            self.device if device is None else device,
            self.dtype if dtype is None else dtype,
            self.index_dtype,
            validate=False,
        )

    def with_values(self, values) -> "CSRMatrix":
        """Same sparsity structure and settings, new values (array or tensor of length nnz)."""
        values = _to_numpy(values).reshape(-1)
        if values.shape != self._values.shape:
            raise ValueError("values must have length nnz")
        return self._like(self._indptr, self._indices, values, self.shape)

    # ------------------------------------------------------------------ conversion
    def to_dense(self, max_elems: int = 50_000_000) -> torch.Tensor:
        """Dense tensor. Guarded: refuses huge matrices (that is the point of CSR)."""
        if self.n_rows * self.n_cols > max_elems:
            raise ValueError(
                f"refusing to densify {self.shape} ({self.n_rows * self.n_cols} elems); "
                "pass a larger max_elems if you really mean it"
            )
        dense = np.zeros(self.shape, dtype=self._values.dtype)
        dense[self._row_ids(), self._indices] = self._values
        return torch.tensor(dense, device=self.device)

    def to_scipy(self):
        import scipy.sparse as sp  # lazy: scipy is only needed for tests/benchmarks

        return sp.csr_matrix((self._values, self._indices, self._indptr), shape=self.shape)

    # ------------------------------------------------------------------ transpose
    def _build_transpose(self) -> "CSRMatrix":
        n_rows, n_cols = self.shape
        # Stable sort by column keeps rows ascending within each column, so the
        # result is canonical without a second pass.
        order = np.argsort(self._indices, kind="stable")
        t_indices = self._row_ids()[order]
        t_values = self._values[order]
        t_indptr = np.zeros(n_cols + 1, dtype=np.int64)
        t_indptr[1:] = np.cumsum(np.bincount(self._indices, minlength=n_cols))
        return self._like(t_indptr, t_indices, t_values, (n_cols, n_rows))

    @property
    def T(self) -> "CSRMatrix":
        """Transpose (cached). Returns self when the matrix is symmetric up to rounding."""
        if self._T is None:
            t = self._build_transpose()
            rtol = 8 * np.finfo(self._values.dtype).eps
            symmetric = (
                self.n_rows == self.n_cols
                and np.array_equal(self._indptr, t._indptr)
                and np.array_equal(self._indices, t._indices)
                and np.allclose(self._values, t._values, rtol=rtol, atol=0.0)
            )
            if symmetric:
                self._symmetric = True
                self._T = self
            else:
                self._symmetric = False
                t._symmetric = False
                t._T = self
                self._T = t
        return self._T

    @property
    def is_symmetric(self) -> bool:
        self.T
        return bool(self._symmetric)

    # ------------------------------------------------------------------ graph helpers
    def add_self_loops(self, fill: float = 1.0) -> "CSRMatrix":
        """A + fill * I (adds to an existing diagonal entry, creates it otherwise)."""
        if self.n_rows != self.n_cols:
            raise ValueError("add_self_loops requires a square matrix")
        diag = np.arange(self.n_rows, dtype=np.int64)
        return CSRMatrix.from_coo(
            np.concatenate([self._row_ids(), diag]),
            np.concatenate([self._indices, diag]),
            np.concatenate([self._values.astype(np.float64), np.full(self.n_rows, float(fill))]),
            self.shape,
            self.device,
            self.dtype,
            self.index_dtype,
        )

    def sym_normalize(self) -> "CSRMatrix":
        """D_r^{-1/2} A D_c^{-1/2} using row sums and column sums.

        For a symmetric A this is the usual GCN / LightGCN normalization. Rows or
        columns that sum to zero get scale 0.
        """
        vals = self._values.astype(np.float64)
        rows = self._row_ids()
        row_sum = np.bincount(rows, weights=vals, minlength=self.n_rows)
        col_sum = np.bincount(self._indices, weights=vals, minlength=self.n_cols)
        new_vals = _inv_sqrt(row_sum)[rows] * vals * _inv_sqrt(col_sum)[self._indices]
        return self._like(self._indptr, self._indices, new_vals, self.shape)
