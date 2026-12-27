#!/usr/bin/env python
"""Time the kernels and a LightGCN training step against PyTorch and SciPy on real graphs.

    python scripts/download_data.py gowalla ml-100k ml-1m
    python bench/run.py                    # CPU, writes bench/results/cpu.csv
    python bench/run.py --device cuda      # GPU, writes bench/results/cuda.csv
    python bench/make_figures.py           # charts and the README table

Workloads
  spmm         LightGCN's normalized adjacency times an (n_nodes x 64) embedding matrix
  gather       100,000 rows picked the way BPR training picks them
  scatter_add  the reverse, summing 100,000 rows into (n_nodes x 64) zeros
  train_step   loss, backward and Adam step of a 3-layer LightGCN on a batch of 2,048

PyTorch gets several ways to do each op, because the obvious one is not always the fastest.
Everything is float32. All variants run in one process with the same thread count, in
interleaved rounds. Each result is first checked against a float64 reference.
"""

import argparse
import csv
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import torch
import torch.nn.functional as F

import gnnsparse
from gnnsparse import CSRMatrix, ops
from gnnsparse.data import BPRSampler, load
from gnnsparse.models import LightGCN

ROOT = Path(__file__).resolve().parent.parent
WIDTH, ROWS, BATCH, LAYERS = 64, 100_000, 2048, 3
ROUNDS, REPS, MAX_SECONDS = 5, 5, 0.3  # per variant and round; at least 2 calls
I32, I64 = torch.int32, torch.int64
FIELDS = (
    "machine device threads default_threads graph nodes nnz op library variant "
    "median_ms p25_ms p75_ms calls rel_error torch scipy gnnsparse"
).split()

warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta")


def torch_csr(A, index_dtype=I64):
    crow, col = A.indptr.to(index_dtype), A.indices.to(index_dtype)
    return torch.sparse_csr_tensor(crow, col, A.values, A.shape)


def mm_reduce(S, X):
    """A separate PyTorch kernel for CSR times dense. CPU only."""
    return torch.sparse.mm(S, X, "sum")


def mm_bag(S, X):
    """The same product as a weighted sum of embedding rows."""
    offsets, weights = S.crow_indices(), S.values()
    return F.embedding_bag(
        S.col_indices(),
        X,
        offsets,
        mode="sum",
        per_sample_weights=weights,
        include_last_offset=True,
    )


def kernel_variants(A, A32, X, idx, src):
    """(op, library, variant) -> function returning the result."""
    n, dev = A.n_rows, X.device
    csr, csr32 = torch_csr(A), torch_csr(A, I32)
    coo = csr.to_sparse_coo().coalesce()
    wide = idx[:, None].expand(-1, WIDTH)
    ones, order = torch.ones(ROWS, device=dev), torch.arange(ROWS, device=dev)
    pick = torch.sparse_coo_tensor(torch.stack([idx, order]), ones, (n, ROWS)).to_sparse_csr()

    def zeros():
        return torch.zeros(n, WIDTH, device=dev)

    out = {
        ("spmm", "gnnsparse", "int64 indices"): lambda: ops.spmm(A, X),
        ("spmm", "gnnsparse", "int32 indices"): lambda: ops.spmm(A32, X),
        ("spmm", "torch", "CSR, int64 indices"): lambda: torch.sparse.mm(csr, X),
        ("spmm", "torch", "CSR, int32 indices"): lambda: torch.sparse.mm(csr32, X),
        ("spmm", "torch", "COO"): lambda: torch.sparse.mm(coo, X),
        ("spmm", "torch", "embedding_bag"): lambda: mm_bag(csr, X),
        ("gather", "gnnsparse", "index check on"): lambda: ops.gather(X, idx),
        ("gather", "gnnsparse", "index check off"): lambda: ops.gather(X, idx, check=False),
        ("gather", "torch", "index_select"): lambda: torch.index_select(X, 0, idx),
        ("gather", "torch", "X[idx]"): lambda: X[idx],
        ("scatter_add", "gnnsparse", "index check on"): lambda: ops.scatter_add(src, idx, n),
        ("scatter_add", "gnnsparse", "index check off"): lambda: ops.scatter_add(
            src, idx, n, check=False
        ),
        ("scatter_add", "torch", "index_add_"): lambda: zeros().index_add_(0, idx, src),
        ("scatter_add", "torch", "scatter_add_"): lambda: zeros().scatter_add_(0, wide, src),
        ("scatter_add", "torch", "index_put_"): lambda: zeros().index_put_((idx,), src, True),
        # Building the selection matrix is not timed, which favors this variant.
        ("scatter_add", "torch", "prebuilt CSR matrix"): lambda: torch.sparse.mm(pick, src),
    }
    if dev.type == "cpu":
        S, Xn = A.to_scipy(), X.numpy()
        out["spmm", "torch", "CSR, reduce='sum'"] = lambda: mm_reduce(csr, X)
        out["spmm", "scipy", "csr_matrix, 1 thread"] = lambda: S @ Xn
    return out


class SymmetricMM(torch.autograd.Function):
    """Any of the products above for a symmetric matrix, with a hand-written backward.
    PyTorch's own backward passes redo work on every call, such as building the transpose;
    this is the workaround a careful PyTorch user would write."""

    @staticmethod
    def forward(ctx, mm, S, X):
        ctx.mm, ctx.S = mm, S
        return mm(S, X)

    @staticmethod
    def backward(ctx, grad):
        return None, None, ctx.mm(ctx.S, grad)


def symmetric(mm):
    return lambda S, X: SymmetricMM.apply(mm, S, X)


def torch_loss(W, S, mm, n_users, users, pos, neg, weight_decay=1e-4):
    """LightGCN.loss written with PyTorch's own ops."""
    layer = total = W
    for _ in range(LAYERS):
        layer = mm(S, layer)
        total = total + layer
    E = total / (LAYERS + 1)
    rows = [users, pos + n_users, neg + n_users]
    u, p, n = (E.index_select(0, r) for r in rows)
    reg = 0.5 * sum(W.index_select(0, r).pow(2).sum() for r in rows) / len(users)
    return F.softplus((u * n).sum(1) - (u * p).sum(1)).mean() + weight_decay * reg


def step_variants(A, data, batch):
    def step(loss_fn, params):
        opt = torch.optim.Adam(params, lr=1e-3)

        def run():
            loss = loss_fn()
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.detach()

        return run

    torch.manual_seed(0)
    model = LightGCN(A, data.n_users, data.n_items, WIDTH, LAYERS)
    out = {("train_step", "gnnsparse", "LightGCN"): (lambda: model.loss(*batch), [model.weight])}
    csr = torch_csr(A)
    variants = [
        ("CSR", csr, torch.sparse.mm),
        ("COO", csr.to_sparse_coo().coalesce(), torch.sparse.mm),
        ("CSR, custom backward", csr, symmetric(torch.sparse.mm)),
        ("embedding_bag, custom backward", csr, symmetric(mm_bag)),
    ]
    if A.device.type == "cpu":
        variants += [
            ("CSR, reduce='sum'", csr, mm_reduce),
            ("CSR, reduce='sum', custom backward", csr, symmetric(mm_reduce)),
        ]
    for name, S, mm in variants:
        W = model.weight.detach().clone().requires_grad_()

        def loss(W=W, S=S, mm=mm):
            return torch_loss(W, S, mm, data.n_users, *batch)

        out["train_step", "torch", name] = (loss, [W])
    return {key: step(*args) for key, args in out.items()}


def references(A, X, idx, src):
    """float64 results from NumPy and SciPy."""
    X, idx, src = X.cpu().double().numpy(), idx.cpu().numpy(), src.cpu().double().numpy()
    scattered = np.zeros((A.n_rows, WIDTH))
    np.add.at(scattered, idx, src)
    return {
        "spmm": A.to_scipy().astype(np.float64) @ X,
        "gather": X[idx],
        "scatter_add": scattered,
    }


def to_numpy(x):
    return np.asarray(x.cpu() if isinstance(x, torch.Tensor) else x, dtype=np.float64)


def time_all(functions, sync):
    times = {key: [] for key in functions}
    for _ in range(ROUNDS):
        for key, fn in functions.items():
            fn()  # warm up after switching variants
            sync()
            began = time.perf_counter()
            for rep in range(REPS):
                start = time.perf_counter()
                if rep >= 2 and start - began > MAX_SECONDS:
                    break
                fn()
                sync()  # on a GPU, wait for the result instead of timing the launch
                times[key].append(1e3 * (time.perf_counter() - start))
    return times


def machine_name(device):
    if device == "cuda":
        return torch.cuda.get_device_name()
    if platform.system() == "Darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    try:
        info = Path("/proc/cpuinfo").read_text().splitlines()
        return next(s.split(":")[1].strip() for s in info if s.startswith("model name"))
    except (OSError, StopIteration):
        return platform.machine()


def low_power_mode():
    if platform.system() != "Darwin":
        return False
    text = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    return any(line.split()[:2] == ["lowpowermode", "1"] for line in text.splitlines())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, nargs="+", default=None, help="CPU thread counts")
    p.add_argument("--graphs", nargs="+", default=["ml-100k", "ml-1m", "gowalla"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    # The middle one is PyTorch's own default: one thread per physical (performance) core.
    threads = args.threads or sorted({1, torch.get_num_threads(), os.cpu_count()})
    if args.device == "cuda":
        threads = [torch.get_num_threads()]
    if low_power_mode():
        print("warning: Low Power Mode is on, so these timings are not representative")
    sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)
    default_threads = torch.get_num_threads()
    common = dict(
        machine=machine_name(args.device),
        device=args.device,
        torch=torch.__version__,
        scipy=scipy.__version__,
        gnnsparse=gnnsparse.__version__,
    )
    records = []
    for graph in args.graphs:
        data = load(graph, args.data_dir)
        A = data.adjacency(args.device)
        A32 = CSRMatrix.from_scipy(A.to_scipy(), args.device, index_dtype=I32)
        torch.manual_seed(0)
        X = torch.randn(A.n_cols, WIDTH).to(args.device)
        src = torch.randn(ROWS, WIDTH).to(args.device)
        users, pos, neg = BPRSampler(data.train).sample(-(-ROWS // 3))
        idx = np.concatenate([users, pos + data.n_users, neg + data.n_users])[:ROWS]
        idx = torch.from_numpy(idx).to(args.device)
        batch = next(iter(BPRSampler(data.train, BATCH, device=args.device)))

        kernels, exact = kernel_variants(A, A32, X, idx, src), references(A, X, idx, src)
        errors = {}
        for key, fn in kernels.items():
            want = exact[key[0]]
            errors[key] = np.abs(to_numpy(fn()) - want).max() / np.abs(want).max()
            if not errors[key] < 1e-5:
                raise SystemExit(f"{graph} {key}: wrong result, relative error {errors[key]:.1e}")
        for t in threads:
            torch.set_num_threads(t)
            steps = step_variants(A, data, batch)
            losses = [fn().item() for fn in steps.values()]
            if np.ptp(losses) > 1e-5 * losses[0]:
                raise SystemExit(f"{graph}: training losses disagree: {losses}")
            for key, ms in time_all({**kernels, **steps}, sync).items():
                p25, median, p75 = np.percentile(ms, [25, 50, 75])
                records.append(
                    dict(
                        common,
                        threads=t,
                        default_threads=int(t == default_threads),
                        graph=graph,
                        nodes=A.n_rows,
                        nnz=A.nnz,
                        op=key[0],
                        library=key[1],
                        variant=key[2],
                        median_ms=f"{median:.4f}",
                        p25_ms=f"{p25:.4f}",
                        p75_ms=f"{p75:.4f}",
                        calls=len(ms),
                        rel_error=f"{errors[key]:.1e}" if key in errors else "",
                    )
                )
                print(f"{graph:8s} t={t:<2d} {' / '.join(key):45s} {median:9.3f} ms", flush=True)

    out = args.out or ROOT / "bench" / "results" / f"{args.device}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
