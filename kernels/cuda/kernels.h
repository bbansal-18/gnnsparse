#pragma once
// CUDA versions of the kernels in cpu/kernels.h, with the same contracts. All pointers are
// device pointers to contiguous row-major buffers. Work is queued on `stream` and the calls
// return without waiting for it. Defined and instantiated in kernels.cu for float/double
// values and int32/int64 indices.
#include <cuda_runtime.h>

#include <cstdint>

namespace gnnsparse::cuda {

// out = A @ X. Deterministic: summation order depends only on each row's own entries.
template <typename scalar_t, typename index_t>
void spmm_csr(const index_t* indptr, const index_t* indices, const scalar_t* values,
              const scalar_t* X, scalar_t* out, int64_t n_rows, int64_t F, cudaStream_t stream);

// out[i, :] = X[idx[i], :]
template <typename scalar_t, typename index_t>
void gather_rows(const scalar_t* X, const index_t* idx, scalar_t* out, int64_t M, int64_t F,
                 cudaStream_t stream);

// out[idx[i], :] += src[i, :]. Not deterministic: repeated indices are added in any order.
template <typename scalar_t, typename index_t>
void scatter_add_rows(const scalar_t* src, const index_t* idx, scalar_t* out, int64_t M, int64_t F,
                      cudaStream_t stream);

}  // namespace gnnsparse::cuda
