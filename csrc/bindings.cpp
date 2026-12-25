// Python bindings. Each op takes tensors and returns a tensor; `out`, when given, is
// written in place and returned. gnnsparse/ops.py validates arguments and gives the
// user-facing error messages. The checks here only guard against memory errors from a
// direct call; index values are not checked.
#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <atomic>
#include <optional>

#include "cpu/kernels.h"
#ifdef GNNSPARSE_WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "cuda/kernels.h"
#endif

namespace {

using at::Tensor;
using OptTensor = std::optional<Tensor>;

#ifdef GNNSPARSE_WITH_CUDA
constexpr bool kHasCuda = true;
#else
constexpr bool kHasCuda = false;
#endif

// Calls the CPU or the CUDA kernel with the given arguments. The CUDA one runs on the
// tensors' device and on PyTorch's current stream, so it is ordered with PyTorch's own ops.
#ifdef GNNSPARSE_WITH_CUDA
#define GNNSPARSE_CALL(device, kernel, ...)                                           \
  if ((device).is_cuda()) {                                                           \
    c10::cuda::CUDAGuard guard(device);                                               \
    gnnsparse::cuda::kernel(__VA_ARGS__, c10::cuda::getCurrentCUDAStream().stream()); \
  } else {                                                                            \
    gnnsparse::cpu::kernel(__VA_ARGS__);                                              \
  }
#else
#define GNNSPARSE_CALL(device, kernel, ...) gnnsparse::cpu::kernel(__VA_ARGS__);
#endif

void check_dense(const Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cpu() || (kHasCuda && t.is_cuda()), name,
              ": gnnsparse was built without support for device ", t.device());
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg(), name,
              " must be a contiguous strided tensor");
}

void check_same_device(const Tensor& t, const Tensor& other, const char* name) {
  TORCH_CHECK(t.device() == other.device(), name, " is on ", t.device(), ", expected ",
              other.device());
}

void check_matrix(const Tensor& t, const char* name) {
  check_dense(t, name);
  TORCH_CHECK(t.dim() == 2, name, " must be 2-D");
}

void check_vector(const Tensor& t, const char* name) {
  check_dense(t, name);
  TORCH_CHECK(t.dim() == 1, name, " must be 1-D");
}

Tensor prepare_out(const OptTensor& out, int64_t rows, int64_t cols, const Tensor& like,
                   bool zero) {
  if (!out.has_value())
    return zero ? at::zeros({rows, cols}, like.options()) : at::empty({rows, cols}, like.options());
  check_matrix(*out, "out");
  check_same_device(*out, like, "out");
  TORCH_CHECK(out->size(0) == rows && out->size(1) == cols, "out has the wrong shape");
  TORCH_CHECK(out->scalar_type() == like.scalar_type(), "out has the wrong dtype");
  // The kernels write through raw pointers, so tell autograd that `out` changed.
  out->unsafeGetTensorImpl()->bump_version();
  return *out;
}

Tensor spmm(const Tensor& indptr, const Tensor& indices, const Tensor& values, const Tensor& X,
            const OptTensor& out_) {
  check_vector(indptr, "indptr");
  check_vector(indices, "indices");
  check_vector(values, "values");
  check_matrix(X, "X");
  check_same_device(indptr, X, "indptr");
  check_same_device(indices, X, "indices");
  check_same_device(values, X, "values");
  TORCH_CHECK(indptr.numel() >= 1, "indptr must not be empty");
  TORCH_CHECK(indices.numel() == values.numel(), "indices and values must have equal length");
  TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), "indptr/indices dtype mismatch");
  TORCH_CHECK(values.scalar_type() == X.scalar_type(), "values/X dtype mismatch");
  const int64_t n_rows = indptr.numel() - 1, F = X.size(1);
  Tensor out = prepare_out(out_, n_rows, F, X, /*zero=*/false);
  if (n_rows == 0 || F == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "gnnsparse::spmm", [&] {
    AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "gnnsparse::spmm", [&] {
      const index_t* ip = indptr.const_data_ptr<index_t>();
      if (X.is_cpu())  // reading device memory here would stall the GPU on every call
        TORCH_CHECK(ip[0] == 0 && ip[n_rows] == indices.numel(), "indptr must span [0, nnz]");
      GNNSPARSE_CALL(X.device(), spmm_csr, ip, indices.const_data_ptr<index_t>(),
                     values.const_data_ptr<scalar_t>(), X.const_data_ptr<scalar_t>(),
                     out.mutable_data_ptr<scalar_t>(), n_rows, F)
    });
  });
  return out;
}

Tensor gather(const Tensor& X, const Tensor& idx, const OptTensor& out_) {
  check_matrix(X, "X");
  check_vector(idx, "idx");
  check_same_device(idx, X, "idx");
  const int64_t M = idx.numel(), F = X.size(1);
  Tensor out = prepare_out(out_, M, F, X, /*zero=*/false);
  if (M == 0 || F == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "gnnsparse::gather", [&] {
    AT_DISPATCH_INDEX_TYPES(idx.scalar_type(), "gnnsparse::gather", [&] {
      GNNSPARSE_CALL(X.device(), gather_rows, X.const_data_ptr<scalar_t>(),
                     idx.const_data_ptr<index_t>(), out.mutable_data_ptr<scalar_t>(), M, F)
    });
  });
  return out;
}

Tensor scatter_add(const Tensor& src, const Tensor& idx, int64_t dim_size, const OptTensor& out_) {
  check_matrix(src, "src");
  check_vector(idx, "idx");
  check_same_device(idx, src, "idx");
  // Honors torch.use_deterministic_algorithms(True), like PyTorch's own ops.
  if (src.is_cuda()) at::globalContext().alertNotDeterministic("gnnsparse.scatter_add on CUDA");
  TORCH_CHECK(idx.numel() == src.size(0), "idx and src must have equal length");
  const int64_t M = src.size(0), F = src.size(1);
  Tensor out = prepare_out(out_, dim_size, F, src, /*zero=*/true);
  if (M == 0 || F == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(src.scalar_type(), "gnnsparse::scatter_add", [&] {
    AT_DISPATCH_INDEX_TYPES(idx.scalar_type(), "gnnsparse::scatter_add", [&] {
      GNNSPARSE_CALL(src.device(), scatter_add_rows, src.const_data_ptr<scalar_t>(),
                     idx.const_data_ptr<index_t>(), out.mutable_data_ptr<scalar_t>(), M, F)
    });
  });
  return out;
}

// How many threads a parallel region in this extension really uses. Tests compare it with
// torch.get_num_threads() to catch a build where at::parallel_for degraded to a serial loop.
int64_t parallel_threads() {
  std::atomic<int64_t> started{0};
  at::parallel_for(0, at::get_num_threads(), 1, [&](int64_t, int64_t) { started++; });
  return started;
}

}  // namespace

PYBIND11_MODULE(_C, m) {
  namespace py = pybind11;
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("spmm", &spmm, py::arg("indptr"), py::arg("indices"), py::arg("values"), py::arg("X"),
        py::arg("out") = py::none(), nogil());
  m.def("gather", &gather, py::arg("X"), py::arg("idx"), py::arg("out") = py::none(), nogil());
  m.def("scatter_add", &scatter_add, py::arg("src"), py::arg("idx"), py::arg("dim_size"),
        py::arg("out") = py::none(), nogil());
  m.def("parallel_threads", &parallel_threads, nogil());
  m.attr("has_cuda") = kHasCuda;
}
