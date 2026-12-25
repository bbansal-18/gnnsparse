#pragma once
// CPU kernels on raw, contiguous, row-major buffers. The Python layer has already
// validated shapes and index values.
#include <ATen/Parallel.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace gnnsparse::cpu {

// Below this many scalar updates, starting threads costs more than it saves.
constexpr int64_t kMinParallelWork = 32768;
constexpr int64_t kRowChunk = 64;

// out = A @ X for CSR A (n_rows x n_cols), X (n_cols x F), out (n_rows x F).
// Every output row is written by exactly one thread, so there are no races and the result
// does not depend on the number of threads.
template <typename scalar_t, typename index_t>
void spmm_csr(const index_t* indptr, const index_t* indices, const scalar_t* values,
              const scalar_t* X, scalar_t* out, int64_t n_rows, int64_t F) {
  auto rows = [=](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; i++) {
      scalar_t* y = out + i * F;
      std::fill(y, y + F, scalar_t(0));
      for (int64_t k = indptr[i], stop = indptr[i + 1]; k < stop; k++) {
        const scalar_t* x = X + static_cast<int64_t>(indices[k]) * F;
        const scalar_t v = values[k];
        for (int64_t f = 0; f < F; f++) y[f] += v * x[f];
      }
    }
  };

  const int64_t work = (static_cast<int64_t>(indptr[n_rows]) + n_rows) * F;
  if (work < kMinParallelWork) {
    rows(0, n_rows);
    return;
  }
  // at::parallel_for hands each thread one fixed block of rows, which stalls on the hub
  // rows of a power-law graph. Start one task per thread and let the tasks take small
  // chunks from a shared counter instead.
  std::atomic<int64_t> next{0};
  at::parallel_for(0, at::get_num_threads(), 1, [&](int64_t, int64_t) {
    for (int64_t begin; (begin = next.fetch_add(kRowChunk, std::memory_order_relaxed)) < n_rows;)
      rows(begin, std::min(begin + kRowChunk, n_rows));
  });
}

// out[i, :] = X[idx[i], :]. Output rows are disjoint, so the loop is race-free.
template <typename scalar_t, typename index_t>
void gather_rows(const scalar_t* X, const index_t* idx, scalar_t* out, int64_t M, int64_t F) {
  const int64_t grain = std::max<int64_t>(1, kMinParallelWork / F);
  at::parallel_for(0, M, grain, [=](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; i++) {
      const scalar_t* s = X + static_cast<int64_t>(idx[i]) * F;
      std::copy(s, s + F, out + i * F);
    }
  });
}

// out[idx[i], :] += src[i, :]. Serial on purpose: repeated indices would make a naive
// parallel loop race.
template <typename scalar_t, typename index_t>
void scatter_add_rows(const scalar_t* src, const index_t* idx, scalar_t* out, int64_t M,
                      int64_t F) {
  for (int64_t i = 0; i < M; i++) {
    scalar_t* d = out + static_cast<int64_t>(idx[i]) * F;
    const scalar_t* s = src + i * F;
    for (int64_t f = 0; f < F; f++) d[f] += s[f];
  }
}

}  // namespace gnnsparse::cpu
