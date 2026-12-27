"""LightGCN against a pure PyTorch version and the paper's dense formula."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gnnsparse.data import BPRSampler, Dataset, Interactions
from gnnsparse.losses import bpr_loss, l2_penalty
from gnnsparse.metrics import evaluate
from gnnsparse.models import LightGCN

N_USERS, N_ITEMS = 60, 90


@pytest.fixture(scope="module")
def data():
    """Two user groups that each prefer their own half of the items."""
    rng = np.random.default_rng(0)
    half = np.arange(N_USERS)[:, None] % 2 == np.arange(N_ITEMS)[None] % 2
    draw = rng.random((N_USERS, N_ITEMS))
    train, test = np.nonzero(half & (draw < 0.25)), np.nonzero(half & (draw > 0.85))
    shape = (N_USERS, N_ITEMS)
    return Dataset("toy", Interactions(*train, *shape), Interactions(*test, *shape))


def torch_loss(W, S, layers, users, pos, neg, wd):
    """The same loss with only PyTorch's own sparse and indexing ops."""
    outs = [W]
    for _ in range(layers):
        outs.append(torch.sparse.mm(S, outs[-1]))
    E = torch.stack(outs).mean(0)
    p, n = pos + N_USERS, neg + N_USERS
    diff = (E[users] * E[p]).sum(1) - (E[users] * E[n]).sum(1)
    reg = 0.5 * (W[users] ** 2 + W[p] ** 2 + W[n] ** 2).sum() / len(users)
    return -F.logsigmoid(diff).mean() + wd * reg


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 2e-4)])
def test_training_matches_pure_pytorch(dev, data, dtype, tol):
    """Same start and same batches: losses and weights agree throughout training."""
    adj = data.adjacency(dev, dtype)
    S = torch.sparse_csr_tensor(adj.indptr, adj.indices, adj.values, adj.shape)
    model = LightGCN(adj, N_USERS, N_ITEMS, dim=16)
    W = model.weight.detach().clone().requires_grad_()
    ours = torch.optim.Adam(model.parameters(), lr=1e-2)
    theirs = torch.optim.Adam([W], lr=1e-2)
    sampler, steps = BPRSampler(data.train, 128, device=dev), 0
    for _ in range(10):
        for batch in sampler:
            a, b = model.loss(*batch, 1e-2), torch_loss(W, S, 3, *batch, 1e-2)
            assert a.item() == pytest.approx(b.item(), rel=tol)
            for loss, opt in ((a, ours), (b, theirs)):
                opt.zero_grad()
                loss.backward()
                opt.step()
            steps += 1
    assert steps >= 50
    torch.testing.assert_close(model.weight.detach(), W.detach(), rtol=tol, atol=tol)


@pytest.mark.parametrize("layers", [0, 1, 4])
def test_forward_is_the_mean_of_propagated_layers(dev, data, layers):
    adj = data.adjacency(dev, torch.float64)
    m = LightGCN(adj, N_USERS, N_ITEMS, 8, layers)
    A = adj.to_dense()
    P = sum(torch.linalg.matrix_power(A, k) for k in range(layers + 1)) / (layers + 1)
    torch.testing.assert_close(m(), P @ m.weight)
    users, items = m.embeddings()
    assert users.shape == (N_USERS, 8) and items.shape == (N_ITEMS, 8)


def test_loss_gradient(data):
    m = LightGCN(data.adjacency(dtype=torch.float64), N_USERS, N_ITEMS, 2, 2)
    batch = [b[:20] for b in next(iter(BPRSampler(data.train)))]

    def f(w):
        return torch.func.functional_call(_LossOnly(m, batch), {"m.weight": w}, ())

    assert torch.autograd.gradcheck(f, (m.weight.detach().requires_grad_(),))


class _LossOnly(torch.nn.Module):
    def __init__(self, m, batch):
        super().__init__()
        self.m, self.batch = m, batch

    def forward(self):
        return self.m.loss(*self.batch, 0.1)


def test_training_learns_the_groups(data):
    """The only learnable signal is group membership, so recall must rise well above chance."""
    m = LightGCN(data.adjacency(), N_USERS, N_ITEMS, 16)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)

    def recall():
        return evaluate(*(e.detach() for e in m.embeddings()), data, 20)["recall@20"]

    chance = 20 / N_ITEMS
    for _ in range(30):
        for batch in BPRSampler(data.train, 256):
            loss = m.loss(*batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
    assert loss.item() < 0.4
    assert recall() > 1.7 * chance


def test_module_conversion_moves_adj(dev, data):
    m = LightGCN(data.adjacency(), N_USERS, N_ITEMS).to(dev).double()
    assert m.adj.dtype == torch.float64 and m.adj.device == m.weight.device
    assert m().dtype == torch.float64
    assert list(m.state_dict()) == ["weight"]


def test_model_rejects_bad_arguments(data):
    adj = data.adjacency()
    with pytest.raises(ValueError):
        LightGCN(adj, N_USERS, N_ITEMS + 1)
    with pytest.raises(ValueError):
        LightGCN(adj, N_USERS, N_ITEMS, n_layers=-1)


def test_losses_by_hand():
    assert bpr_loss(torch.zeros(3), torch.zeros(3)).item() == pytest.approx(np.log(2))
    big = torch.tensor([1e4], requires_grad=True)
    loss = bpr_loss(-big, big)
    loss.backward()
    assert loss.item() == 2e4 and big.grad.item() == 2.0  # no overflow, gradient intact
    x = torch.tensor([[1.0, 2.0], [3.0, 0.0]])
    assert l2_penalty(x, x).item() == 0.5 * 28 / 2
