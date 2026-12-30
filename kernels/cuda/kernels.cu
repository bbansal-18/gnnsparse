// This file includes no PyTorch headers, so nvcc only has to compile plain CUDA code.
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "kernels.h"

namespace gnnsparse::cuda {

constexpr int WARP = 32;
constexpr int ELEMWISE_THREADS = 256;
constexpr size_t MAX_GRID_X = 65535;  // grid-stride loops cover the rest

inline void check_launch(const char* what) {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

inline unsigned grid_for(size_t n, int threads) {
  size_t blocks = (n + threads - 1) / threads;
  return (unsigned)std::min(std::max<size_t>(blocks, 1), MAX_GRID_X);
}

// ---------------------------------------------------------------- spmm
// out = A @ X for CSR A (n_rows x n_cols), X (n_cols x F), out (n_rows x F).
//
// Two kernels, split by row length, each writing only its own rows (so every
// output element is written exactly once and `out` need not be zeroed):
//
//   * short rows (nnz <= SPMM_LONG_ROW): one warp per (row, 64-wide feature tile);
//   * long rows  (nnz >  SPMM_LONG_ROW): one block of SPMM_WARPS warps per
//     (row, tile). The warps take interleaved 32-nonzero chunks of the row and
//     their partial sums are combined through shared memory. Without this, a
//     few hub rows (thousands of nonzeros on power-law graphs) keep one warp
//     busy long after the rest of the GPU has finished.
//
// Inside a warp, lane l covers features f0 = tile*64 + l and f0 + 32, so reads
// of X rows and writes of out are coalesced, and a row's indices are read once
// for every 64 features. Each chunk's (column, value) pairs are loaded one per
// lane and broadcast with shuffles. Nonzeros are spread over SPMM_UNROLL
// independent accumulators, which keeps several loads of X in flight and
// shortens each running sum (smaller rounding error than one long sum).
//
// The summation order depends only on the row's own nonzeros, never on thread
// scheduling, so results are deterministic (no atomics), and identical rows give
// identical results wherever they sit in the matrix.
constexpr int SPMM_WARPS = 8;  // warps per block (rows per block, short kernel)
constexpr int SPMM_FPL = 2;    // features per lane: tile width = 64
constexpr int SPMM_TILE = WARP * SPMM_FPL;
constexpr int SPMM_UNROLL = 4;         // independent accumulators per feature
constexpr size_t SPMM_LONG_ROW = 256;  // rows longer than this use the block kernel
constexpr unsigned SPMM_LONG_BLOCKS = 1024;
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ float fused_madd(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double fused_madd(double a, double b, double c) { return fma(a, b, c); }

// Adds the nonzeros [chunk, min(chunk + 32, end)) of one row into acc.
// Must be called by all 32 lanes of a warp with the same chunk/end.
template <typename scalar_t, typename index_t>
__device__ __forceinline__ void spmm_chunk(const index_t* __restrict__ indices,
                                           const scalar_t* __restrict__ values,
                                           const scalar_t* __restrict__ X, size_t chunk, size_t end,
                                           size_t F, size_t f0, bool ok0, bool ok1, int lane,
                                           scalar_t (&acc)[SPMM_UNROLL][SPMM_FPL]) {
  const size_t k = chunk + lane;
  index_t my_col = 0;
  scalar_t my_val = 0;
  if (k < end) {
    my_col = indices[k];
    my_val = values[k];
  }
  const size_t left = end - chunk;
  const int n = left < (size_t)WARP ? (int)left : WARP;  // warp-uniform

  int j = 0;
  for (; j + SPMM_UNROLL <= n; j += SPMM_UNROLL) {
#pragma unroll
    for (int u = 0; u < SPMM_UNROLL; u++) {
      const size_t base = (size_t)__shfl_sync(FULL_MASK, my_col, j + u) * F;
      const scalar_t v = __shfl_sync(FULL_MASK, my_val, j + u);
      if (ok0) acc[u][0] = fused_madd(v, X[base + f0], acc[u][0]);
      if (ok1) acc[u][1] = fused_madd(v, X[base + f0 + WARP], acc[u][1]);
    }
  }
  for (; j < n; j++) {
    const size_t base = (size_t)__shfl_sync(FULL_MASK, my_col, j) * F;
    const scalar_t v = __shfl_sync(FULL_MASK, my_val, j);
    if (ok0) acc[0][0] = fused_madd(v, X[base + f0], acc[0][0]);
    if (ok1) acc[0][1] = fused_madd(v, X[base + f0 + WARP], acc[0][1]);
  }
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t spmm_combine(const scalar_t (&acc)[SPMM_UNROLL][SPMM_FPL],
                                                 int f) {
  static_assert(SPMM_UNROLL == 4, "spmm_combine assumes 4 accumulators");
  return (acc[0][f] + acc[1][f]) + (acc[2][f] + acc[3][f]);
}

template <typename scalar_t, typename index_t>
__global__ void spmm_short_rows_kernel(const index_t* __restrict__ indptr,
                                       const index_t* __restrict__ indices,
                                       const scalar_t* __restrict__ values,
                                       const scalar_t* __restrict__ X, scalar_t* __restrict__ out,
                                       size_t n_rows, size_t F) {
  const int lane = threadIdx.x;
  const size_t f0 = (size_t)blockIdx.y * SPMM_TILE + lane;
  const bool ok0 = f0 < F, ok1 = f0 + WARP < F;

  for (size_t row = (size_t)blockIdx.x * blockDim.y + threadIdx.y; row < n_rows;
       row += (size_t)gridDim.x * blockDim.y) {
    const size_t begin = (size_t)indptr[row], end = (size_t)indptr[row + 1];
    if (end - begin > SPMM_LONG_ROW) continue;  // handled by the long-row kernel

    scalar_t acc[SPMM_UNROLL][SPMM_FPL] = {};
    for (size_t chunk = begin; chunk < end; chunk += WARP)
      spmm_chunk(indices, values, X, chunk, end, F, f0, ok0, ok1, lane, acc);
    if (ok0) out[row * F + f0] = spmm_combine(acc, 0);
    if (ok1) out[row * F + f0 + WARP] = spmm_combine(acc, 1);
  }
}

template <typename scalar_t, typename index_t>
__global__ void spmm_long_rows_kernel(const index_t* __restrict__ indptr,
                                      const index_t* __restrict__ indices,
                                      const scalar_t* __restrict__ values,
                                      const scalar_t* __restrict__ X, scalar_t* __restrict__ out,
                                      size_t n_rows, size_t F) {
  static_assert(SPMM_WARPS == 8, "the cross-warp reduction below assumes 8 warps");
  __shared__ scalar_t partial[SPMM_WARPS][SPMM_TILE];
  const int lane = threadIdx.x, warp = threadIdx.y;
  const size_t f0 = (size_t)blockIdx.y * SPMM_TILE + lane;
  const bool ok0 = f0 < F, ok1 = f0 + WARP < F;

  for (size_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
    const size_t begin = (size_t)indptr[row], end = (size_t)indptr[row + 1];
    if (end - begin <= SPMM_LONG_ROW) continue;  // block-uniform: same row for all warps

    scalar_t acc[SPMM_UNROLL][SPMM_FPL] = {};
    for (size_t chunk = begin + (size_t)warp * WARP; chunk < end;
         chunk += (size_t)SPMM_WARPS * WARP)
      spmm_chunk(indices, values, X, chunk, end, F, f0, ok0, ok1, lane, acc);
    partial[warp][lane] = spmm_combine(acc, 0);
    partial[warp][lane + WARP] = spmm_combine(acc, 1);
    __syncthreads();

    if (warp == 0) {
#pragma unroll
      for (int h = 0; h < SPMM_FPL; h++) {
        const int c = lane + h * WARP;
        const scalar_t s = ((partial[0][c] + partial[1][c]) + (partial[2][c] + partial[3][c])) +
                           ((partial[4][c] + partial[5][c]) + (partial[6][c] + partial[7][c]));
        if (h == 0 ? ok0 : ok1) out[row * F + f0 + h * WARP] = s;
      }
    }
    __syncthreads();  // partial[] is reused for the next row
  }
}

// ---------------------------------------------------------------- gather
// out[i, :] = X[idx[i], :]. One thread per output element; consecutive threads
// cover consecutive features, so both the read and the write are coalesced.
template <typename scalar_t, typename index_t>
__global__ void gather_rows_kernel(const scalar_t* __restrict__ X, const index_t* __restrict__ idx,
                                   scalar_t* __restrict__ out, size_t M, size_t F) {
  const size_t total = M * F;
  for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < total;
       g += (size_t)gridDim.x * blockDim.x) {
    const size_t i = g / F, f = g - i * F;
    out[g] = X[(size_t)idx[i] * F + f];
  }
}

// ---------------------------------------------------------------- scatter_add
// out[idx[i], :] += src[i, :]. One thread per source element with atomicAdd, so
// duplicate indices are safe. Unlike the serial CPU kernel, the order in which
// duplicates are added is not fixed, so results can differ from run to run in
// the last bits (float addition is not associative).
template <typename scalar_t, typename index_t>
__global__ void scatter_add_rows_kernel(const scalar_t* __restrict__ src,
                                        const index_t* __restrict__ idx, scalar_t* __restrict__ out,
                                        size_t M, size_t F) {
  const size_t total = M * F;
  for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < total;
       g += (size_t)gridDim.x * blockDim.x) {
    const size_t i = g / F, f = g - i * F;
    atomicAdd(out + (size_t)idx[i] * F + f, src[g]);
  }
}

template <typename scalar_t, typename index_t>
void spmm_csr(const index_t* indptr, const index_t* indices, const scalar_t* values,
              const scalar_t* X, scalar_t* out, int64_t n_rows, int64_t F, cudaStream_t stream) {
  if (n_rows <= 0 || F <= 0) return;
  const size_t f_tiles = (F + SPMM_TILE - 1) / SPMM_TILE;
  if (f_tiles > MAX_GRID_X)
    throw std::runtime_error("spmm: feature width F too large for the CUDA kernel");
  const dim3 block(WARP, SPMM_WARPS);

  const dim3 grid_short(grid_for(n_rows, SPMM_WARPS), (unsigned)f_tiles);
  spmm_short_rows_kernel<scalar_t, index_t>
      <<<grid_short, block, 0, stream>>>(indptr, indices, values, X, out, n_rows, F);
  check_launch("spmm (short rows)");

  const unsigned long_blocks = (unsigned)std::min<size_t>(n_rows, (size_t)SPMM_LONG_BLOCKS);
  const dim3 grid_long(long_blocks, (unsigned)f_tiles);
  spmm_long_rows_kernel<scalar_t, index_t>
      <<<grid_long, block, 0, stream>>>(indptr, indices, values, X, out, n_rows, F);
  check_launch("spmm (long rows)");
}

template <typename scalar_t, typename index_t>
void gather_rows(const scalar_t* X, const index_t* idx, scalar_t* out, int64_t M, int64_t F,
                 cudaStream_t stream) {
  if (M <= 0 || F <= 0) return;
  gather_rows_kernel<scalar_t, index_t>
      <<<grid_for(M * F, ELEMWISE_THREADS), ELEMWISE_THREADS, 0, stream>>>(X, idx, out, M, F);
  check_launch("gather");
}

template <typename scalar_t, typename index_t>
void scatter_add_rows(const scalar_t* src, const index_t* idx, scalar_t* out, int64_t M, int64_t F,
                      cudaStream_t stream) {
  if (M <= 0 || F <= 0) return;
  scatter_add_rows_kernel<scalar_t, index_t>
      <<<grid_for(M * F, ELEMWISE_THREADS), ELEMWISE_THREADS, 0, stream>>>(src, idx, out, M, F);
  check_launch("scatter_add");
}

#define GNNSPARSE_INSTANTIATE(S, I)                                                          \
  template void spmm_csr<S, I>(const I*, const I*, const S*, const S*, S*, int64_t, int64_t, \
                               cudaStream_t);                                                \
  template void gather_rows<S, I>(const S*, const I*, S*, int64_t, int64_t, cudaStream_t);   \
  template void scatter_add_rows<S, I>(const S*, const I*, S*, int64_t, int64_t, cudaStream_t);
GNNSPARSE_INSTANTIATE(float, int32_t)
GNNSPARSE_INSTANTIATE(float, int64_t)
GNNSPARSE_INSTANTIATE(double, int32_t)
GNNSPARSE_INSTANTIATE(double, int64_t)
#undef GNNSPARSE_INSTANTIATE

}  // namespace gnnsparse::cuda
