# gnnsparse

CSR sparse kernels (SpMM, gather, scatter-add) for PyTorch tensors, written as a C++ extension.

**Status: in development.** The CPU kernels work. Gradient rules, the LightGCN example and
the CUDA build are not in place yet.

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
Y = spmm(A, torch.randn(3, 8))  # (2, 8)
```

## Test

```bash
pytest -m "not cuda"
```
