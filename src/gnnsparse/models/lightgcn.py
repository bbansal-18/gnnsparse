"""LightGCN (He et al., SIGIR 2020), written from the paper's equations."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn

from ..csr import CSRMatrix
from ..functional import gather, spmm
from ..losses import bpr_loss, l2_penalty


class LightGCN(nn.Module):
    """One embedding table E_0 for users and items, smoothed over the interaction graph.

        E_{k+1} = A_hat E_k,     E = mean(E_0, ..., E_K),     score(u, i) = <E[u], E[i]>

    There are no weight matrices, nonlinearities or self-loops; E_0 is the only parameter.

    `adj` is the normalized (n_users + n_items)^2 adjacency, users first, for example from
    `Dataset.adjacency()`. It follows the module through .to(), but it is not part of
    state_dict(), because it is input data.
    """

    def __init__(
        self, adj: CSRMatrix, n_users: int, n_items: int, dim: int = 64, n_layers: int = 3
    ):
        super().__init__()
        n = n_users + n_items
        if adj.shape != (n, n):
            raise ValueError(f"adj must have shape {(n, n)}; got {adj.shape}")
        if n_layers < 0:
            raise ValueError("n_layers must be non-negative")
        self.adj = adj
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.weight = nn.Parameter(torch.empty(n, dim, device=adj.device, dtype=adj.dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=0.1)

    def _apply(self, fn, recurse=True):
        # .to(), .cuda(), .double() and so on act on parameters only; keep adj in step.
        super()._apply(fn, recurse)
        w = self.weight
        if (self.adj.device, self.adj.dtype) != (w.device, w.dtype):
            self.adj = self.adj.to(w.device, w.dtype)
        return self

    def forward(self) -> Tensor:
        """Final embeddings of all nodes, users first: shape (n_users + n_items, dim)."""
        layer = total = self.weight
        for _ in range(self.n_layers):
            layer = spmm(self.adj, layer)
            total = total + layer
        return total / (self.n_layers + 1)

    def embeddings(self) -> Tuple[Tensor, Tensor]:
        """Final (user, item) embeddings."""
        user, item = self().split([self.n_users, self.n_items])
        return user, item

    def loss(self, users: Tensor, pos: Tensor, neg: Tensor, weight_decay: float = 1e-4) -> Tensor:
        """BPR loss of a batch, plus an L2 penalty on the batch's layer-0 embeddings only."""
        rows = [users, pos + self.n_users, neg + self.n_users]
        E = self()
        u, p, n = (gather(E, r) for r in rows)
        reg = l2_penalty(*(gather(self.weight, r) for r in rows))
        return bpr_loss((u * p).sum(1), (u * n).sum(1)) + weight_decay * reg
