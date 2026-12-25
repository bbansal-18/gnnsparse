"""Loaders for files fetched by scripts/download_data.py. Nothing is downloaded here."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .interactions import Dataset, Interactions

_MOVIELENS = {"ml-100k": ("u.data", "\t"), "ml-1m": ("ratings.dat", "::")}
NAMES = ("gowalla", *_MOVIELENS)


def _require(path: Path, name: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run: python scripts/download_data.py {name}")
    return path


def _read_user_lines(path: Path):
    """Lines of "user item item ...": returns parallel user and item arrays."""
    users, items = [], []
    with open(path) as f:
        for line in f:
            ids = np.array(line.split(), dtype=np.int64)
            if ids.size:
                users.append(np.full(ids.size - 1, ids[0]))
                items.append(ids[1:])
    return np.concatenate(users), np.concatenate(items)


def load_gowalla(root) -> Dataset:
    """The LightGCN authors' train/test split, from root/gowalla/{train,test}.txt."""
    folder = Path(root) / "gowalla"
    tr_u, tr_i = _read_user_lines(_require(folder / "train.txt", "gowalla"))
    te_u, te_i = _read_user_lines(_require(folder / "test.txt", "gowalla"))
    shape = int(max(tr_u.max(), te_u.max())) + 1, int(max(tr_i.max(), te_i.max())) + 1
    return Dataset("gowalla", Interactions(tr_u, tr_i, *shape), Interactions(te_u, te_i, *shape))


def load_movielens(root, name: str = "ml-100k", test_fraction: float = 0.2, seed=0) -> Dataset:
    """MovieLens with every rating treated as one implicit interaction.

    MovieLens has no standard split for this task. This one holds out a random
    `test_fraction` of each user's items (rounded down). It depends only on the file,
    `test_fraction` and `seed`, so keep `seed` fixed when comparing training runs.
    """
    if name not in _MOVIELENS:
        raise ValueError(f"unknown MovieLens dataset {name!r}; choose from {list(_MOVIELENS)}")
    if not 0 <= test_fraction < 1:
        raise ValueError("test_fraction must be in [0, 1)")
    filename, sep = _MOVIELENS[name]
    text = _require(Path(root) / name / filename, name).read_text(encoding="latin-1")
    ids = np.loadtxt(
        text.replace(sep, "\t").splitlines(), delimiter="\t", usecols=(0, 1), dtype=np.int64
    )
    _, users = np.unique(ids[:, 0], return_inverse=True)  # ids have gaps; make them 0..n-1
    _, items = np.unique(ids[:, 1], return_inverse=True)
    pairs = Interactions(users, items, users.max() + 1, items.max() + 1)

    shuffled = np.lexsort((np.random.default_rng(seed).random(len(pairs)), pairs.users))
    rank = np.empty(len(pairs), dtype=np.int64)  # random position within the user's items
    rank[shuffled] = np.arange(len(pairs)) - pairs.indptr[pairs.users]
    held_out = rank < np.floor(test_fraction * pairs.counts[pairs.users])

    def part(mask):
        return Interactions(pairs.users[mask], pairs.items[mask], pairs.n_users, pairs.n_items)

    return Dataset(name, part(~held_out), part(held_out))


def load(name: str, root="data", **kwargs) -> Dataset:
    """Load a dataset by name: "gowalla", "ml-100k" or "ml-1m"."""
    if name == "gowalla":
        return load_gowalla(root, **kwargs)
    return load_movielens(root, name, **kwargs)
