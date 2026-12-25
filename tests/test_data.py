"""Dataset loading, the adjacency matrix and BPR sampling, on small synthetic files."""

import numpy as np
import pytest
import torch

from gnnsparse.data import BPRSampler, Dataset, Interactions, load, load_gowalla, load_movielens


@pytest.fixture
def pairs():
    rng = np.random.default_rng(0)
    users, items = rng.integers(0, 29, 400), rng.integers(0, 50, 400)  # user 29 has no items
    return Interactions(users, items, 30, 50)


def as_set(x):
    return set(zip(x.users.tolist(), x.items.tolist()))


# ------------------------------------------------------------------ interactions
def test_interactions_are_sorted_and_unique():
    x = Interactions([2, 0, 2, 2], [1, 3, 0, 1], 4, 5)
    assert x.users.tolist() == [0, 2, 2] and x.items.tolist() == [3, 0, 1]
    assert x.counts.tolist() == [1, 0, 2, 0] and x.indptr.tolist() == [0, 1, 1, 3, 3]


def test_contains_matches_a_python_set(pairs):
    u, i = (a.ravel() for a in np.meshgrid(np.arange(30), np.arange(50)))
    known = as_set(pairs)
    np.testing.assert_array_equal(pairs.contains(u, i), [p in known for p in zip(u, i)])


def test_select_lists_the_pairs_of_the_given_users(pairs):
    users = np.array([7, 29, 0, 7])
    row, items = pairs.select(users)
    want = [(r, i) for r, u in enumerate(users) for (v, i) in sorted(as_set(pairs)) if v == u]
    assert list(zip(row, items)) == want


@pytest.mark.parametrize("u,i", [([4], [0]), ([0], [5]), ([-1], [0]), ([0], [-1]), ([0, 1], [0])])
def test_bad_interactions_are_rejected(u, i):
    with pytest.raises(ValueError):
        Interactions(u, i, 4, 5)


# ------------------------------------------------------------------ files
def test_load_gowalla(tmp_path):
    folder = tmp_path / "gowalla"
    folder.mkdir()
    (folder / "train.txt").write_text("0 3 1\n1 0\n2 2 4\n")
    (folder / "test.txt").write_text("0 5\n1 \n")  # user 1 has no test items
    d = load_gowalla(tmp_path)
    assert (d.n_users, d.n_items) == (3, 6)
    assert as_set(d.train) == {(0, 3), (0, 1), (1, 0), (2, 2), (2, 4)}
    assert as_set(d.test) == {(0, 5)}


@pytest.mark.parametrize(
    "name,file,sep", [("ml-100k", "u.data", "\t"), ("ml-1m", "ratings.dat", "::")]
)
def test_movielens_split(tmp_path, name, file, sep):
    rng = np.random.default_rng(1)
    raw = {(int(u) * 3 + 1, int(i) * 2 + 5) for u, i in rng.integers(0, 40, (600, 2))}
    (tmp_path / name).mkdir()
    lines = [sep.join(map(str, (u, i, 4, 978300760))) for u, i in raw]
    (tmp_path / name / file).write_text("\n".join(lines) + "\n")

    d = load(name, tmp_path)
    everything = Interactions(
        np.concatenate([d.train.users, d.test.users]),
        np.concatenate([d.train.items, d.test.items]),
        d.n_users,
        d.n_items,
    )
    assert len(everything) == len(d.train) + len(d.test) == len(raw)  # disjoint and complete
    np.testing.assert_array_equal(d.test.counts, everything.counts // 5)
    u_ids, i_ids = (np.array(sorted({p[k] for p in raw})) for k in (0, 1))
    assert set(zip(u_ids[everything.users].tolist(), i_ids[everything.items].tolist())) == raw

    assert as_set(load_movielens(tmp_path, name).test) == as_set(d.test)
    assert as_set(load_movielens(tmp_path, name, seed=1).test) != as_set(d.test)


def test_missing_file_names_the_download_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py gowalla"):
        load("gowalla", tmp_path)
    with pytest.raises(ValueError):
        load("netflix", tmp_path)


# ------------------------------------------------------------------ adjacency
def test_adjacency_matches_the_dense_formula(pairs):
    d = Dataset("toy", pairs, Interactions([0], [0], 30, 50))
    R = np.zeros((30, 50))
    R[pairs.users, pairs.items] = 1
    A = np.block([[np.zeros((30, 30)), R], [R.T, np.zeros((50, 50))]])
    deg = A.sum(1)
    s = np.divide(1, np.sqrt(deg), out=np.zeros(80), where=deg > 0)  # isolated nodes stay zero
    adj = d.adjacency(dtype=torch.float64)
    np.testing.assert_allclose(adj.to_dense().numpy(), s[:, None] * A * s, rtol=1e-12)
    assert adj.is_symmetric and adj.T is adj


# ------------------------------------------------------------------ sampling
def test_sampled_triples_are_valid(pairs):
    s = BPRSampler(pairs, batch_size=64, seed=0)
    batches = list(s)
    assert len(batches) == len(s)
    u, p, n = (torch.cat(c).numpy() for c in zip(*batches))
    assert u.size == len(pairs)
    assert pairs.contains(u, p).all() and not pairs.contains(u, n).any()


def test_sampler_is_reproducible_and_epochs_differ(pairs):
    a, b = BPRSampler(pairs, seed=5), BPRSampler(pairs, seed=5)
    first, second = next(iter(a)), next(iter(a))
    assert all(torch.equal(x, y) for x, y in zip(first, next(iter(b))))
    assert not torch.equal(first[2], second[2])
    assert not torch.equal(first[2], next(iter(BPRSampler(pairs, seed=6)))[2])


def test_sampling_distribution():
    """Users uniform; positives and negatives uniform given the user (5-sigma bounds)."""
    x = Interactions([0, 1, 1, 1, 3], [0, 0, 1, 2, 4], 4, 5)  # user 2 is never sampled
    n = 60_000
    u, p, neg = BPRSampler(x, seed=0).sample(n)
    for draws, allowed in [
        (u, [0, 1, 3]),
        (p[u == 1], [0, 1, 2]),
        (neg[u == 1], [3, 4]),
        (neg[u == 0], [1, 2, 3, 4]),
    ]:
        values, counts = np.unique(draws, return_counts=True)
        assert values.tolist() == allowed
        q = 1 / len(allowed)
        assert np.abs(counts - draws.size * q).max() < 5 * np.sqrt(draws.size * q * (1 - q))


def test_sampler_rejects_impossible_inputs():
    with pytest.raises(ValueError, match="no negatives"):
        BPRSampler(Interactions([0, 0], [0, 1], 1, 2))
    with pytest.raises(ValueError):
        BPRSampler(Interactions([], [], 1, 2))
