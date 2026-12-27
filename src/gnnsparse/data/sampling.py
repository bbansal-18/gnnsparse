"""Sampling (user, positive item, negative item) triples for the BPR loss."""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import torch
from torch import Tensor

from .interactions import Interactions


class BPRSampler:
    """Triples as in the LightGCN authors' code: a user drawn uniformly, one of that user's
    training items, and an item the user has no training interaction with.

    Iterating yields one epoch: as many triples as there are training pairs, in batches.
    Each new iteration continues the same random stream.
    """

    def __init__(self, train: Interactions, batch_size: int = 2048, seed=0, device=None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not len(train):
            raise ValueError("there are no training interactions to sample from")
        if train.counts.max() >= train.n_items:
            raise ValueError("a user has interacted with every item, so has no negatives")
        self.train = train
        self.batch_size = batch_size
        self.device = device
        self._active = np.flatnonzero(train.counts)  # users with something to sample
        self._rng = np.random.default_rng(seed)

    def sample(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t, rng = self.train, self._rng
        users = self._active[rng.integers(0, self._active.size, n)]
        pos = t.items[t.indptr[users] + rng.integers(0, t.counts[users])]
        neg = rng.integers(0, t.n_items, n)
        redo = np.flatnonzero(t.contains(users, neg))
        while redo.size:
            neg[redo] = rng.integers(0, t.n_items, redo.size)
            redo = redo[t.contains(users[redo], neg[redo])]
        return users, pos, neg

    def state_dict(self) -> dict:
        """The random stream's position, for resuming a run exactly."""
        return self._rng.bit_generator.state

    def load_state_dict(self, state: dict) -> None:
        self._rng.bit_generator.state = state

    def __len__(self) -> int:
        return -(-len(self.train) // self.batch_size)

    def __iter__(self) -> Iterator[Tuple[Tensor, Tensor, Tensor]]:
        epoch = [torch.from_numpy(a).to(self.device) for a in self.sample(len(self.train))]
        for start in range(0, len(self.train), self.batch_size):
            users, pos, neg = (a[start : start + self.batch_size] for a in epoch)
            yield users, pos, neg
