#pragma once
// CUDA versions of the kernels in cpu_kernels.h. Same contracts:
//   * all buffers are compact float32 device arrays;
//   * index arrays (indptr, indices, idx) hold exact integers stored as float32
//     (the Python layer keeps them below 2**24);
//   * index values are already validated by the Python layer (or the caller
//     passed check=False and owns the consequences).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace sparse_cuda {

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
// shortens each running sum (smaller float32 rounding error than one long sum).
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

// Adds the nonzeros [chunk, min(chunk + 32, end)) of one row into acc.
// Must be called by all 32 lanes of a warp with the same chunk/end.
__device__ __forceinline__ void spmm_chunk(const float* __restrict__ indices,
                                           const float* __restrict__ values,
                                           const float* __restrict__ X, size_t chunk, size_t end,
                                           size_t F, size_t f0, bool ok0, bool ok1, int lane,
                                           float (&acc)[SPMM_UNROLL][SPMM_FPL]) {
  const size_t k = chunk + lane;
  float my_col = 0.0f;  // column index, still in its float32 encoding
  float my_val = 0.0f;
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
      const float v = __shfl_sync(FULL_MASK, my_val, j + u);
      if (ok0) acc[u][0] = fmaf(v, X[base + f0], acc[u][0]);
      if (ok1) acc[u][1] = fmaf(v, X[base + f0 + WARP], acc[u][1]);
    }
  }
  for (; j < n; j++) {
    const size_t base = (size_t)__shfl_sync(FULL_MASK, my_col, j) * F;
    const float v = __shfl_sync(FULL_MASK, my_val, j);
    if (ok0) acc[0][0] = fmaf(v, X[base + f0], acc[0][0]);
    if (ok1) acc[0][1] = fmaf(v, X[base + f0 + WARP], acc[0][1]);
  }
}

__device__ __forceinline__ float spmm_combine(const float (&acc)[SPMM_UNROLL][SPMM_FPL], int f) {
  static_assert(SPMM_UNROLL == 4, "spmm_combine assumes 4 accumulators");
  return (acc[0][f] + acc[1][f]) + (acc[2][f] + acc[3][f]);
}

__global__ void spmm_short_rows_kernel(const float* __restrict__ indptr,
                                       const float* __restrict__ indices,
                                       const float* __restrict__ values,
                                       const float* __restrict__ X, float* __restrict__ out,
                                       size_t n_rows, size_t F) {
  const int lane = threadIdx.x;
  const size_t f0 = (size_t)blockIdx.y * SPMM_TILE + lane;
  const bool ok0 = f0 < F, ok1 = f0 + WARP < F;

  for (size_t row = (size_t)blockIdx.x * blockDim.y + threadIdx.y; row < n_rows;
       row += (size_t)gridDim.x * blockDim.y) {
    const size_t begin = (size_t)indptr[row], end = (size_t)indptr[row + 1];
    if (end - begin > SPMM_LONG_ROW) continue;  // handled by the long-row kernel

    float acc[SPMM_UNROLL][SPMM_FPL] = {};
    for (size_t chunk = begin; chunk < end; chunk += WARP)
      spmm_chunk(indices, values, X, chunk, end, F, f0, ok0, ok1, lane, acc);
    if (ok0) out[row * F + f0] = spmm_combine(acc, 0);
    if (ok1) out[row * F + f0 + WARP] = spmm_combine(acc, 1);
  }
}

__global__ void spmm_long_rows_kernel(const float* __restrict__ indptr,
                                      const float* __restrict__ indices,
                                      const float* __restrict__ values, const float* __restrict__ X,
                                      float* __restrict__ out, size_t n_rows, size_t F) {
  static_assert(SPMM_WARPS == 8, "the cross-warp reduction below assumes 8 warps");
  __shared__ float partial[SPMM_WARPS][SPMM_TILE];
  const int lane = threadIdx.x, warp = threadIdx.y;
  const size_t f0 = (size_t)blockIdx.y * SPMM_TILE + lane;
  const bool ok0 = f0 < F, ok1 = f0 + WARP < F;

  for (size_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
    const size_t begin = (size_t)indptr[row], end = (size_t)indptr[row + 1];
    if (end - begin <= SPMM_LONG_ROW) continue;  // block-uniform: same row for all warps

    float acc[SPMM_UNROLL][SPMM_FPL] = {};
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
        const float s = ((partial[0][c] + partial[1][c]) + (partial[2][c] + partial[3][c])) +
                        ((partial[4][c] + partial[5][c]) + (partial[6][c] + partial[7][c]));
        if (h == 0 ? ok0 : ok1) out[row * F + f0 + h * WARP] = s;
      }
    }
    __syncthreads();  // partial[] is reused for the next row
  }
}

inline void spmm_csr(const float* indptr, const float* indices, const float* values, const float* X,
                     float* out, size_t n_rows, size_t F) {
  if (n_rows == 0 || F == 0) return;
  const size_t f_tiles = (F + SPMM_TILE - 1) / SPMM_TILE;
  if (f_tiles > MAX_GRID_X)
    throw std::runtime_error("spmm: feature width F too large for the CUDA kernel");
  const dim3 block(WARP, SPMM_WARPS);

  const dim3 grid_short(grid_for(n_rows, SPMM_WARPS), (unsigned)f_tiles);
  spmm_short_rows_kernel<<<grid_short, block>>>(indptr, indices, values, X, out, n_rows, F);
  check_launch("spmm (short rows)");

  const unsigned long_blocks = (unsigned)std::min<size_t>(n_rows, (size_t)SPMM_LONG_BLOCKS);
  const dim3 grid_long(long_blocks, (unsigned)f_tiles);
  spmm_long_rows_kernel<<<grid_long, block>>>(indptr, indices, values, X, out, n_rows, F);
  check_launch("spmm (long rows)");
}

// ---------------------------------------------------------------- gather
// out[i, :] = X[idx[i], :]. One thread per output element; consecutive threads
// cover consecutive features, so both the read and the write are coalesced.
__global__ void gather_rows_kernel(const float* __restrict__ X, const float* __restrict__ idx,
                                   float* __restrict__ out, size_t M, size_t F) {
  const size_t total = M * F;
  for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < total;
       g += (size_t)gridDim.x * blockDim.x) {
    const size_t i = g / F, f = g - i * F;
    out[g] = X[(size_t)idx[i] * F + f];
  }
}

inline void gather_rows(const float* X, const float* idx, float* out, size_t M, size_t F) {
  if (M == 0 || F == 0) return;
  gather_rows_kernel<<<grid_for(M * F, ELEMWISE_THREADS), ELEMWISE_THREADS>>>(X, idx, out, M, F);
  check_launch("gather");
}

// ---------------------------------------------------------------- scatter_add
// out[idx[i], :] += src[i, :]. One thread per source element with atomicAdd, so
// duplicate indices are safe. Unlike the serial CPU kernel, the order in which
// duplicates are added is not fixed, so results can differ from run to run in
// the last bits (float addition is not associative).
__global__ void scatter_add_rows_kernel(const float* __restrict__ src,
                                        const float* __restrict__ idx, float* __restrict__ out,
                                        size_t M, size_t F) {
  const size_t total = M * F;
  for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; g < total;
       g += (size_t)gridDim.x * blockDim.x) {
    const size_t i = g / F, f = g - i * F;
    atomicAdd(out + (size_t)idx[i] * F + f, src[g]);
  }
}

inline void scatter_add_rows(const float* src, const float* idx, float* out, size_t M, size_t F) {
  if (M == 0 || F == 0) return;
  scatter_add_rows_kernel<<<grid_for(M * F, ELEMWISE_THREADS), ELEMWISE_THREADS>>>(src, idx, out, M,
                                                                                   F);
  check_launch("scatter_add");
}

}  // namespace sparse_cuda
