// Python bindings. Each op takes tensors and returns a tensor; `out`, when given, is
// written in place and returned. gnnsparse/ops.py validates arguments and gives the
// user-facing error messages. The checks here only guard against memory errors from a
// direct call; index values are not checked.
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <optional>

#include "cpu/kernels.h"

namespace {

using at::Tensor;
using OptTensor = std::optional<Tensor>;

void check_dense(const Tensor& t, const char* name) {
  TORCH_CHECK(t.device().is_cpu(), name, ": gnnsparse was built without support for device ",
              t.device());
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg(), name,
              " must be a contiguous strided tensor");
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
      TORCH_CHECK(ip[0] == 0 && ip[n_rows] == indices.numel(), "indptr must span [0, nnz]");
      gnnsparse::cpu::spmm_csr<scalar_t, index_t>(
          ip, indices.const_data_ptr<index_t>(), values.const_data_ptr<scalar_t>(),
          X.const_data_ptr<scalar_t>(), out.mutable_data_ptr<scalar_t>(), n_rows, F);
    });
  });
  return out;
}

Tensor gather(const Tensor& X, const Tensor& idx, const OptTensor& out_) {
  check_matrix(X, "X");
  check_vector(idx, "idx");
  const int64_t M = idx.numel(), F = X.size(1);
  Tensor out = prepare_out(out_, M, F, X, /*zero=*/false);
  if (M == 0 || F == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "gnnsparse::gather", [&] {
    AT_DISPATCH_INDEX_TYPES(idx.scalar_type(), "gnnsparse::gather", [&] {
      gnnsparse::cpu::gather_rows<scalar_t, index_t>(X.const_data_ptr<scalar_t>(),
                                                     idx.const_data_ptr<index_t>(),
                                                     out.mutable_data_ptr<scalar_t>(), M, F);
    });
  });
  return out;
}

Tensor scatter_add(const Tensor& src, const Tensor& idx, int64_t dim_size, const OptTensor& out_) {
  check_matrix(src, "src");
  check_vector(idx, "idx");
  TORCH_CHECK(idx.numel() == src.size(0), "idx and src must have equal length");
  const int64_t M = src.size(0), F = src.size(1);
  Tensor out = prepare_out(out_, dim_size, F, src, /*zero=*/true);
  if (M == 0 || F == 0) return out;
  AT_DISPATCH_FLOATING_TYPES(src.scalar_type(), "gnnsparse::scatter_add", [&] {
    AT_DISPATCH_INDEX_TYPES(idx.scalar_type(), "gnnsparse::scatter_add", [&] {
      gnnsparse::cpu::scatter_add_rows<scalar_t, index_t>(
          src.const_data_ptr<scalar_t>(), idx.const_data_ptr<index_t>(),
          out.mutable_data_ptr<scalar_t>(), M, F);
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
  m.attr("has_cuda") = false;
}
