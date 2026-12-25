"""Losses for training on implicit feedback."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def bpr_loss(pos_scores: Tensor, neg_scores: Tensor) -> Tensor:
    """Mean of -log sigmoid(pos - neg), written as softplus so it never overflows."""
    return F.softplus(neg_scores - pos_scores).mean()


def l2_penalty(*embeddings: Tensor) -> Tensor:
    """Half the summed squared entries of the given batch rows, divided by the batch size.

    This is the normalization in the LightGCN authors' code. A mean over all entries, or
    leaving out the factor 1/2, would change what a given weight decay means. Pass one
    tensor each for users, positives and negatives; a row drawn twice counts twice.
    """
    return 0.5 * sum(e.pow(2).sum() for e in embeddings) / embeddings[0].shape[0]
