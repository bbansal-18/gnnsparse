# gnnsparse

[![ci](https://github.com/bbansal-18/gnnsparse/actions/workflows/ci.yml/badge.svg)](https://github.com/bbansal-18/gnnsparse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Status:** early release (0.1.0). Results of the full 1,000-epoch Gowalla training runs are
still to come.

Three sparse operations for graph neural networks in PyTorch, with C++ and CUDA kernels and
custom gradient rules, plus a LightGCN recommender built on them.

| | |
|---|---|
| `spmm(A, X)` | sparse CSR matrix times dense matrix |
| `gather(X, idx)` | pick rows: `out[i] = X[idx[i]]` |
| `scatter_add(src, idx, n)` | sum rows: `out[idx[i]] += src[i]` |

## Install

Needs Python 3.10+, PyTorch 2.4+ and a C++17 compiler. Install PyTorch first, then:

```bash
git clone https://github.com/bbansal-18/gnnsparse && cd gnnsparse
pip install "setuptools>=77,<82" wheel
pip install --no-build-isolation -e .
```

`--no-build-isolation` compiles against the PyTorch you already have. The CUDA kernels are
built when PyTorch sees a GPU and `nvcc` is installed; set `GNNSPARSE_CUDA=1` to require them
or `GNNSPARSE_CUDA=0` to leave them out. `gnnsparse._C.has_cuda` tells you which build you
have.

## Quickstart

```python
import torch
from gnnsparse import CSRMatrix, spmm

A = CSRMatrix.from_coo(row=[0, 1, 1], col=[1, 0, 2], val=[1.0, 2.0, 3.0], shape=(2, 3))
X = torch.randn(3, 8, requires_grad=True)

Y = spmm(A, X)  # same values as A.to_dense() @ X
Y.sum().backward()  # X.grad is A^T times a matrix of ones
```

## Train LightGCN

```bash
python scripts/download_data.py ml-100k
python examples/lightgcn_gowalla.py --dataset ml-100k --epochs 60
```

This logs the loss, Recall@20 and NDCG@20 to `runs/`. The defaults are the paper's Gowalla
settings; for Gowalla itself, download `gowalla` and leave out `--dataset` and `--epochs`.
Add `--device cuda` to train on a GPU, and `--resume` to continue an interrupted run.

<!-- training:start -->
<!-- training:end -->

## Benchmarks

<!-- results:start -->

**CPU** (Apple M2 Pro, 8 threads, PyTorch 2.9.1; [all measurements](bench/results/cpu.csv)):

| Gowalla, ms per call | gnnsparse | PyTorch | Fastest PyTorch variant tried | Ratio |
|---|---|---|---|---|
| SpMM | 2.93 | 4.45 | CSR, reduce='sum' | 1.5x |
| Gather | 1.05 | 0.95 | index_select | 0.9x |
| Scatter-add | 2.83 | 2.67 | index_put_ | 0.9x |
| LightGCN training step | 35.8 | 51.9 | CSR, reduce='sum', custom backward | 1.5x |

Training with PyTorch's built-in gradients only: 220 ms at best (COO), 6.2x our time.

**GPU** (Tesla T4, PyTorch 2.14.1+cu130; [all measurements](bench/results/cuda.csv)):

| Gowalla, ms per call | gnnsparse | PyTorch | Fastest PyTorch variant tried | Ratio |
|---|---|---|---|---|
| SpMM | 1.40 | 1.15 | CSR, int32 indices | 0.8x |
| Gather | 0.41 | 0.27 | X[idx] | 0.7x |
| Scatter-add | 0.50 | 0.39 | prebuilt CSR matrix | 0.8x |
| LightGCN training step | 15.5 | 11.8 | CSR, custom backward | 0.8x |

Training with PyTorch's built-in gradients only: 27.5 ms at best (CSR), 1.8x our time.

![Benchmark charts, cpu](bench/figures/cpu.png)

![Benchmark charts, cuda](bench/figures/cuda.png)

Memory for the same Gowalla matrix (70,839 nodes, 1,620,256 stored values, float32), computed from its size: 20.1 GB dense, 20.0 MB as CSR with int64 indices, 13.2 MB with int32 indices.

<!-- results:end -->
Each number is the median time of one call. The ratio is PyTorch's time divided by ours, so
above 1 means gnnsparse is faster. Some context for reading them:

- **PyTorch gets its best shot.** [bench/run.py](bench/run.py) times several PyTorch versions
  of each op, and the table uses the fastest. The obvious call, `torch.sparse.mm(S, X)`, is
  far from the fastest on this CPU; `torch.sparse.mm(S, X, "sum")` runs a different kernel and
  comes much closer to ours.
- **Most of the training gain is the backward pass.** PyTorch's built-in sparse gradients redo
  work, such as building the transposed matrix, on every call. With a hand-written backward
  that reuses the symmetric matrix, PyTorch gets most of that time back.
- **On the GPU, PyTorch is faster.** Its sparse product uses NVIDIA's cuSPARSE, which beats our
  CUDA kernel here. Training with gnnsparse still beats PyTorch's built-in sparse gradients on
  the two larger graphs, but not the hand-written backward pass.
- **These ratios belong to this hardware.** On x86 CPUs, PyTorch can use Intel MKL for sparse
  products, so expect different ones there.
- gnnsparse is timed with its index range check on, which is the default. On a GPU the
  check waits for the device, which costs about 0.1 ms per call; `check=False` skips it.

To reproduce: download the three datasets, then run `bench/run.py` and
`bench/make_figures.py` (needs `pip install -e ".[bench]" --no-build-isolation`).

## How it works

- **Canonical CSR.** `CSRMatrix` sorts column indices within each row and sums duplicates
  when it is built. That makes the transpose cheap to build, and symmetric matrices reuse
  themselves as their own transpose.
- **Gradients.** Each op is linear, so its backward pass applies the transpose: `spmm` with
  `A.T`, and `gather` and `scatter_add` for each other. These run on PyTorch's autograd
  engine and are themselves differentiable, so second-order gradients work.
- **Uneven rows.** A few rows of a real graph hold a large share of the entries. CPU threads
  take 64 rows at a time from a shared counter. The CUDA kernel gives short rows one warp
  each and splits rows with more than 256 entries across eight.
- **Determinism.** CPU results do not depend on the thread count. On a GPU, `scatter_add`
  uses atomic additions whose order varies, so its last digits can change between runs, and
  `torch.use_deterministic_algorithms(True)` rejects it.

## Limitations

- The sparse matrix is a constant: there is no gradient for its values.
- `scatter_add` on the CPU uses one thread.
- Values are float32 or float64. There is no mixed precision, batching or sparse output.
- Installation is from source only.

## Tests

```bash
pip install --no-build-isolation -e ".[test]"
pytest
```

The tests compare every op with SciPy, PyTorch and plain Python loops, check gradients
against finite differences, and compare LightGCN training step by step with a version that
uses only PyTorch's own ops. CI runs them on Linux and macOS. The GPU tests are run by hand
on Colab and are skipped where there is no GPU. The SpMM, gather and scatter-add tests also
pass there under NVIDIA's `compute-sanitizer` memory checker with no errors.

## Roadmap

Gradients for matrix values (SDDMM), graph attention, neighbor sampling, prebuilt wheels.

## Credits

- LightGCN: He et al., [LightGCN: Simplifying and Powering Graph Convolution Network for
  Recommendation](https://arxiv.org/abs/2002.02126), SIGIR 2020.
- BPR loss: Rendle et al., [BPR: Bayesian Personalized Ranking from Implicit
  Feedback](https://arxiv.org/abs/1205.2618), UAI 2009.
- The kernels began as part of a course project; see [NOTICE](NOTICE).

## Use of AI

Claude Code, Anthropic's AI coding tool, was used throughout development, for the code, tests,
benchmarks and documentation. The results are checked by the tests and benchmarks described
above, which anyone can rerun.
