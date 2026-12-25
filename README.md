# gnnsparse

CSR sparse kernels (SpMM, gather, scatter-add) for PyTorch tensors, written as a C++ extension
with custom gradient rules, plus a LightGCN recommender built on them.

**Status: in development.** The CPU kernels, gradients and LightGCN training work. The CUDA
build, benchmarks and full Gowalla results are not in place yet.

## Install from source

Needs Python 3.10+, PyTorch and a C++17 compiler. Install PyTorch first, then:

```bash
pip install --no-build-isolation -e ".[test]"
```

`--no-build-isolation` makes the extension compile against the PyTorch you already have.

## Example

```python
import torch
from gnnsparse import CSRMatrix, spmm

A = CSRMatrix.from_coo(row=[0, 1, 1], col=[1, 0, 2], val=[1.0, 2.0, 3.0], shape=(2, 3))
X = torch.randn(3, 8, requires_grad=True)
spmm(A, X).sum().backward()  # X.grad is A^T times a matrix of ones
```

Gradients flow through the dense input. The sparse matrix is a constant.

## Train LightGCN

```bash
python scripts/download_data.py ml-100k
python examples/lightgcn_gowalla.py --dataset ml-100k --epochs 60
```

This logs the loss, Recall@20 and NDCG@20 to `runs/`. The defaults are the paper's Gowalla
settings; for Gowalla itself, download `gowalla` and leave out `--dataset` and `--epochs`.

## Test

```bash
pytest -m "not cuda"
```
