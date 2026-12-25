"""Top-K ranking metrics over the full item catalog."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import Tensor

from .data import Dataset


@torch.no_grad()
def evaluate(
    user_emb: Tensor, item_emb: Tensor, data: Dataset, k: int = 20, batch_size: int = 1024
) -> Dict[str, float]:
    """Recall@k and NDCG@k, averaged over the users who have test items.

    Every item is ranked by dot product, with the user's training items excluded.

        recall = hits in the top k / number of test items
        NDCG   = sum over hits of 1/log2(rank + 1), divided by the same sum for a perfect
                 ranking, which has min(k, number of test items) hits
    """
    if user_emb.shape[0] != data.n_users or item_emb.shape[0] != data.n_items:
        raise ValueError("embedding tables do not match the dataset's user and item counts")
    if k < 1:
        raise ValueError("k must be positive")
    if not (torch.isfinite(user_emb).all() and torch.isfinite(item_emb).all()):
        raise ValueError("embeddings contain NaN or infinity")  # topk would rank NaN first
    users = np.flatnonzero(data.test.counts)
    if not users.size:
        raise ValueError("there are no test interactions")
    device = user_emb.device
    depth = min(k, data.n_items)
    discount = 1 / torch.log2(torch.arange(2, depth + 2, dtype=torch.float64, device=device))
    ideal = discount.cumsum(0)

    def pairs(part, batch):
        return tuple(torch.from_numpy(a).to(device) for a in part.select(batch))

    recall = ndcg = 0.0
    for start in range(0, users.size, batch_size):
        batch = users[start : start + batch_size]
        scores = user_emb[torch.from_numpy(batch).to(device)] @ item_emb.T
        scores[pairs(data.train, batch)] = -torch.inf
        relevant = torch.zeros_like(scores, dtype=torch.bool)
        relevant[pairs(data.test, batch)] = True
        top_scores, top = scores.topk(depth, dim=1)
        # With fewer than k unseen items, topk runs into excluded ones; they are not hits.
        hits = (relevant.gather(1, top) & (top_scores > -torch.inf)).double()
        n_test = torch.from_numpy(data.test.counts[batch]).to(device)
        recall += (hits.sum(1) / n_test).sum().item()
        ndcg += (hits @ discount / ideal[n_test.clamp(max=depth) - 1]).sum().item()
    return {f"recall@{k}": recall / users.size, f"ndcg@{k}": ndcg / users.size}
