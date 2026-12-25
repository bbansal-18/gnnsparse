"""Recall@k and NDCG@k against a per-user Python loop and hand-computed cases."""

import math

import numpy as np
import pytest
import torch

from gnnsparse.data import Dataset, Interactions
from gnnsparse.metrics import evaluate


def loop_oracle(U, V, data, k):
    recalls, ndcgs = [], []
    for u in range(data.n_users):
        seen = set(data.train.items[data.train.users == u].tolist())
        want = set(data.test.items[data.test.users == u].tolist())
        if not want:
            continue
        scores = [(-float(np.dot(U[u], V[i])), i) for i in range(data.n_items) if i not in seen]
        top = [i for _, i in sorted(scores)[:k]]
        gain = sum(1 / math.log2(r + 2) for r, i in enumerate(top) if i in want)
        best = sum(1 / math.log2(r + 2) for r in range(min(k, len(want))))
        recalls.append(len(want & set(top)) / len(want))
        ndcgs.append(gain / best)
    return {f"recall@{k}": np.mean(recalls), f"ndcg@{k}": np.mean(ndcgs)}


def toy(rng, n_users=23, n_items=31):
    mask = rng.random((n_users, n_items))
    mask[4] = 0.9  # a user without any interactions
    mask[5, 3:], mask[5, :3] = 0.1, 0.4  # a user with only three unseen items, all in test
    train, test = np.nonzero(mask < 0.3), np.nonzero((mask >= 0.3) & (mask < 0.5))
    shape = (n_users, n_items)
    return Dataset("toy", Interactions(*train, *shape), Interactions(*test, *shape))


@pytest.mark.parametrize("k", [1, 5, 20, 31, 100])
@pytest.mark.parametrize("batch_size", [1, 7, 1024])
def test_matches_loop_oracle(k, batch_size):
    rng = np.random.default_rng(k)
    data = toy(rng)
    U, V = rng.standard_normal((23, 4)), rng.standard_normal((31, 4))
    got = evaluate(torch.tensor(U), torch.tensor(V), data, k, batch_size)
    assert got == pytest.approx(loop_oracle(U, V, data, k), rel=1e-12)


def one_user(train, test, scores, k):
    n = len(scores)
    d = Dataset(
        "x", Interactions([0] * len(train), train, 1, n), Interactions([0] * len(test), test, 1, n)
    )
    r = evaluate(torch.ones(1, 1), torch.tensor(scores)[:, None], d, k)
    return tuple(r.values())


def test_hand_computed_cases():
    # Ranking is 3, 2, 1, 0; the test items 2 and 0 land at ranks 2 and 4.
    recall, ndcg = one_user([], [0, 2], [1.0, 2.0, 3.0, 4.0], 2)
    assert recall == 0.5
    assert ndcg == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    # Excluding training item 3 moves both up by one.
    assert one_user([3], [1, 2], [1.0, 2.0, 3.0, 4.0], 2) == pytest.approx((1.0, 1.0))
    # A perfect top-k scores NDCG 1 even with more test items than k.
    assert one_user([], [1, 2, 3], [1.0, 2.0, 3.0, 4.0], 2) == pytest.approx((2 / 3, 1.0))


def test_invalid_inputs_are_rejected():
    data = toy(np.random.default_rng(0))
    U, V = torch.ones(23, 2), torch.ones(31, 2)
    bad = V.clone()
    bad[3, 0] = float("nan")
    for args in [(V, U, data), (U, bad, data), (U, V, data, 0)]:
        with pytest.raises(ValueError):
            evaluate(*args)
