"""Builds gnnsparse._C. Project metadata lives in pyproject.toml."""

import os
import platform
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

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

setup(
    ext_modules=[
        CppExtension(
            "gnnsparse._C",
            ["csrc/bindings.cpp"],
            depends=["csrc/cpu/kernels.h"],
            extra_compile_args=["-O3", *openmp_compile],
            extra_link_args=openmp_link,
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
