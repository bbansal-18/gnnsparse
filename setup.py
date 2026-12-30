"""Builds gnnsparse._C. Project metadata lives in pyproject.toml."""

import os
import platform
import sys

import torch
from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

# at::parallel_for is a header template that silently compiles to a serial loop unless this
# extension is itself built with OpenMP. On macOS, do not link an OpenMP library: the one
# PyTorch ships is already loaded by the time this extension is imported, and linking would
# record a Homebrew path and pull in a second runtime.
if sys.platform == "darwin":
    openmp_compile, openmp_link = ["-Xclang", "-fopenmp"], []
    # Python may be a universal build, but PyTorch is not.
    os.environ.setdefault("ARCHFLAGS", f"-arch {platform.machine()}")
else:
    openmp_compile, openmp_link = ["-fopenmp"], ["-fopenmp"]

# Build the CUDA kernels when there is a GPU and a CUDA toolkit. GNNSPARSE_CUDA=1 insists on
# them (for example when building without a GPU attached) and GNNSPARSE_CUDA=0 leaves them out.
choice = os.environ.get("GNNSPARSE_CUDA", "auto")
if choice not in ("auto", "0", "1"):
    raise SystemExit(f"GNNSPARSE_CUDA must be 0 or 1, got {choice!r}")
with_cuda = choice == "1" or (
    choice == "auto" and torch.cuda.is_available() and CUDA_HOME is not None
)
if with_cuda and (torch.version.cuda is None or CUDA_HOME is None):
    raise SystemExit("GNNSPARSE_CUDA=1 needs a CUDA build of PyTorch and a CUDA toolkit (nvcc)")
if choice == "auto" and torch.cuda.is_available() and CUDA_HOME is None:
    print("gnnsparse: no CUDA toolkit (nvcc) found; building for CPU only", file=sys.stderr)

cxx_flags = ["-O3", *openmp_compile]
common = dict(
    name="gnnsparse._C",
    depends=["kernels/cpu/kernels.h", "kernels/cuda/kernels.h"],
    extra_link_args=openmp_link,
)
if with_cuda:
    extension = CUDAExtension(
        sources=["kernels/bindings.cpp", "kernels/cuda/kernels.cu"],
        define_macros=[("GNNSPARSE_WITH_CUDA", None)],
        extra_compile_args={"cxx": cxx_flags, "nvcc": ["-O3"]},
        **common,
    )
else:
    extension = CppExtension(
        sources=["kernels/bindings.cpp"], extra_compile_args={"cxx": cxx_flags}, **common
    )

setup(
    ext_modules=[extension],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
