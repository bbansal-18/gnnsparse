"""User-item interactions, stored as sorted item lists per user."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch

from ..csr import CSRMatrix


class Interactions:
    """A set of (user, item) pairs. Repeated pairs are stored once.

    User u's items are items[indptr[u]:indptr[u + 1]], in increasing order.
    """

    def __init__(self, users, items, n_users: int, n_items: int):
        users, items = np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)
        if users.shape != items.shape or users.ndim != 1:
            raise ValueError("users and items must be 1-D and of equal length")
        if users.size and (
            min(users.min(), items.min()) < 0 or users.max() >= n_users or items.max() >= n_items
        ):
            raise ValueError("user or item id out of range")
        self.n_users, self.n_items = int(n_users), int(n_items)
        # One sorted integer per pair makes membership tests a binary search.
        self._keys = np.unique(users * self.n_items + items)
        self.users, self.items = np.divmod(self._keys, max(self.n_items, 1))
        self.counts = np.bincount(self.users, minlength=self.n_users)
        self.indptr = np.concatenate([[0], np.cumsum(self.counts)])

    def __len__(self) -> int:
        return self._keys.size

    def contains(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Elementwise: is (users[i], items[i]) in the set?"""
        if not self._keys.size:
            return np.zeros(np.shape(users), dtype=bool)
        keys = users * self.n_items + items
        pos = np.minimum(np.searchsorted(self._keys, keys), self._keys.size - 1)
        return self._keys[pos] == keys

    def select(self, users: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """All pairs of the given users, as (position in `users`, item)."""
        counts = self.counts[users]
        row = np.repeat(np.arange(len(users)), counts)
        first_of_row = np.cumsum(counts) - counts
        return row, self.items[self.indptr[users][row] + np.arange(row.size) - first_of_row[row]]


@dataclass(frozen=True)
class Dataset:
    name: str
    train: Interactions
    test: Interactions

    @property
    def n_users(self) -> int:
        return self.train.n_users

    @property
    def n_items(self) -> int:
        return self.train.n_items

    def adjacency(self, device=None, dtype=torch.float32, index_dtype=torch.int64) -> CSRMatrix:
        """LightGCN's D^{-1/2} A D^{-1/2} over the training pairs, without self-loops.

        Nodes 0..n_users-1 are users and n_users..n_users+n_items-1 are items. Every pair is
        stored twice, as user-to-item and item-to-user, so the matrix is symmetric.
        """
        u, i = self.train.users, self.train.items + self.n_users
        n = self.n_users + self.n_items
        A = CSRMatrix.from_coo(
            np.concatenate([u, i]),
            np.concatenate([i, u]),
            shape=(n, n),
            device=device,
            dtype=dtype,
            index_dtype=index_dtype,
        )
        return A.sym_normalize()

    def __repr__(self) -> str:
        return (
            f"Dataset({self.name}: {self.n_users:,} users, {self.n_items:,} items, "
            f"{len(self.train):,} train / {len(self.test):,} test pairs)"
        )
