import numpy as np
import pytest
import torch
from reference import DT, from_coo, randn, scatter_oracle, to_idx, to_t

from gnnsparse.ops import gather, scatter_add, spmm

FS = [1, 3, 32, 64, 65]


@pytest.fixture(autouse=True)
def _every_dtype(value_dtype):
    """Run every test in this file in float32 and float64."""


# ----------------------------------------------------------------------------- gather
@pytest.mark.parametrize("F", FS)
@pytest.mark.parametrize("N,M", [(1, 1), (1, 5), (7, 3), (50, 200), (200, 50)])
def test_gather_matches_numpy(dev, N, M, F):
    """gather is a pure copy, so it must match fancy indexing exactly."""
    rng = np.random.default_rng(0)
    X = randn(rng, N, F)
    ix = rng.integers(0, N, M)
    got = gather(to_t(X, dev), to_idx(ix, dev)).cpu().numpy()
    np.testing.assert_array_equal(got, X[ix])


def test_gather_permutation_and_reverse(dev):
    X = randn(np.random.default_rng(1), 20, 4)
    perm = np.random.default_rng(2).permutation(20)
    np.testing.assert_array_equal(gather(to_t(X, dev), to_idx(perm, dev)).cpu().numpy(), X[perm])
    np.testing.assert_array_equal(
        gather(to_t(X, dev), to_idx(np.arange(19, -1, -1), dev)).cpu().numpy(), X[::-1]
    )


def test_gather_out_overwritten_and_returned(dev):
    X = randn(np.random.default_rng(3), 9, 4)
    ix = np.array([8, 0, 0, 3])
    out = to_t(np.full((4, 4), np.nan), dev)
    ret = gather(to_t(X, dev), to_idx(ix, dev), out=out)
    assert ret is out
    np.testing.assert_array_equal(out.cpu().numpy(), X[ix])


def test_gather_empty_idx(dev):
    X = to_t(np.ones((5, 3)), dev)
    assert gather(X, to_idx([], dev)).cpu().numpy().shape == (0, 3)


def test_gather_non_compact_X(dev):
    Xnp = randn(np.random.default_rng(4), 10, 5)
    Xt = to_t(np.ascontiguousarray(Xnp.T), dev).permute(1, 0)  # strided view
    assert not Xt.is_contiguous()
    ix = np.array([9, 2, 2, 0])
    np.testing.assert_array_equal(gather(Xt, to_idx(ix, dev)).cpu().numpy(), Xnp[ix])


def test_gather_does_not_mutate_inputs(dev):
    Xnp = randn(np.random.default_rng(5), 6, 3)
    ix = np.array([5, 1, 1])
    X, idx = to_t(Xnp, dev), to_idx(ix, dev)
    gather(X, idx)
    np.testing.assert_array_equal(X.cpu().numpy(), Xnp)
    np.testing.assert_array_equal(idx.cpu().numpy(), ix)


@pytest.mark.parametrize("bad", [[4], [-1], [0, 3, 4], [2**31], [-(2**40)]])
def test_gather_rejects_out_of_range_indices(dev, bad):
    X = to_t(np.ones((4, 2)), dev)
    with pytest.raises(ValueError):
        gather(X, to_idx(bad, dev))


@pytest.mark.parametrize("bad", [torch.float32, torch.bool, torch.uint8, torch.int16])
def test_index_dtype_must_be_int32_or_int64(dev, bad):
    X = to_t(np.ones((4, 2)), dev)
    idx = torch.zeros(4, dtype=bad, device=dev)
    with pytest.raises(TypeError):
        gather(X, idx)
    with pytest.raises(TypeError):
        scatter_add(X, idx, 3)


def test_int32_and_int64_indices_agree(dev):
    rng = np.random.default_rng(6)
    X, ix = to_t(randn(rng, 30, 7), dev), rng.integers(0, 30, 30)
    i32, i64 = to_idx(ix, dev, torch.int32), to_idx(ix, dev, torch.int64)
    assert torch.equal(gather(X, i32), gather(X, i64))
    a, b = scatter_add(X, i32, 30), scatter_add(X, i64, 30)
    np.testing.assert_allclose(a.cpu().numpy(), b.cpu().numpy(), **DT.tol)


def test_non_contiguous_idx(dev):
    X = to_t(np.arange(12).reshape(6, 2), dev)
    idx = to_idx([5, 0, 3, 0, 1, 0], dev)[::2]
    assert not idx.is_contiguous()
    assert torch.equal(gather(X, idx), X[idx])
    assert torch.equal(scatter_add(X[:3], idx, 6), torch.zeros_like(X).index_add_(0, idx, X[:3]))


def test_gradients_are_never_dropped_silently(dev):
    X = to_t(np.ones((3, 2)), dev).requires_grad_()
    idx = to_idx([0, 1, 1], dev)
    with pytest.raises(RuntimeError, match="requires grad"):
        gather(X, idx)
    with pytest.raises(RuntimeError, match="requires grad"):
        scatter_add(X, idx, 3)


@pytest.mark.parametrize("F", FS)
def test_match_torch_index_ops(dev, F):
    """Second oracle: PyTorch's own index_select and index_add_."""
    rng = np.random.default_rng(7)
    X, idx = to_t(randn(rng, 40, F), dev), to_idx(rng.integers(0, 40, 200), dev)
    assert torch.equal(gather(X, idx), torch.index_select(X, 0, idx))
    S = to_t(randn(rng, 200, F), dev)
    want = torch.zeros(40, F, dtype=DT.torch, device=dev).index_add_(0, idx, S)
    np.testing.assert_allclose(scatter_add(S, idx, 40).cpu().numpy(), want.cpu().numpy(), **DT.tol)


def test_gather_check_false_skips_validation(dev):
    X = np.arange(8, dtype=DT.np).reshape(4, 2)
    got = gather(to_t(X, dev), to_idx([3, 0], dev), check=False).cpu().numpy()
    np.testing.assert_array_equal(got, X[[3, 0]])


def test_gather_argument_validation(dev):
    X = to_t(np.ones((4, 2)), dev)
    idx = to_idx([0, 1], dev)
    with pytest.raises(TypeError):
        gather(np.ones((4, 2), DT.np), idx)
    with pytest.raises(TypeError):
        gather(X, np.array([0, 1]))
    with pytest.raises(ValueError):  # X not 2-D
        gather(to_t(np.ones(4), dev), idx)
    with pytest.raises(ValueError):  # idx not 1-D
        gather(X, to_idx(np.zeros((2, 1), int), dev))
    with pytest.raises(ValueError):  # wrong out shape
        gather(X, idx, out=torch.empty((3, 2), device=dev, dtype=DT.torch))
    with pytest.raises(ValueError):  # non-compact out
        gather(X, idx, out=to_t(np.zeros((2, 2)), dev).permute(1, 0))
    Xs = to_t(np.ones((2, 3)), dev)
    with pytest.raises(ValueError):
        gather(Xs, to_idx([0, 1], dev), out=Xs)


def test_device_mismatch(dev, other_dev):
    with pytest.raises(ValueError):
        gather(to_t(np.ones((3, 2)), dev), to_idx([0], other_dev))
    with pytest.raises(ValueError):
        scatter_add(to_t(np.ones((1, 2)), dev), to_idx([0], other_dev), 3)


# ------------------------------------------------------------------------ scatter_add
@pytest.mark.parametrize("F", FS)
@pytest.mark.parametrize("N,M", [(1, 1), (1, 40), (7, 3), (50, 200), (200, 50)])
def test_scatter_matches_oracle(dev, N, M, F):
    rng = np.random.default_rng(10)
    S = randn(rng, M, F)
    ix = rng.integers(0, N, M)
    got = scatter_add(to_t(S, dev), to_idx(ix, dev), N).cpu().numpy()
    np.testing.assert_allclose(got, scatter_oracle(S, ix, N), **DT.tol)


def test_scatter_all_duplicates_hot_row(dev):
    """Worst case for atomics/races: every update hits the same row."""
    rng = np.random.default_rng(11)
    M, N, F = 5000, 4, 8
    S = randn(rng, M, F)
    ix = np.full(M, 2)
    got = scatter_add(to_t(S, dev), to_idx(ix, dev), N).cpu().numpy()
    np.testing.assert_allclose(got, scatter_oracle(S, ix, N), **DT.loose)
    assert np.all(got[[0, 1, 3]] == 0)


def test_scatter_zipf_indices(dev):
    rng = np.random.default_rng(12)
    N, M, F = 300, 4000, 16
    ix = np.minimum(rng.zipf(1.5, M) - 1, N - 1)  # heavy-tailed popularity
    S = randn(rng, M, F)
    got = scatter_add(to_t(S, dev), to_idx(ix, dev), N).cpu().numpy()
    np.testing.assert_allclose(got, scatter_oracle(S, ix, N), **DT.loose)


def test_scatter_unique_permutation_is_exact(dev):
    rng = np.random.default_rng(13)
    S = randn(rng, 25, 4)
    perm = rng.permutation(25)
    got = scatter_add(to_t(S, dev), to_idx(perm, dev), 25).cpu().numpy()
    expected = np.zeros_like(S)
    expected[perm] = S
    np.testing.assert_array_equal(got, expected)


def test_scatter_accumulates_into_out(dev):
    rng = np.random.default_rng(14)
    N, M, F = 12, 30, 5
    base = randn(rng, N, F)
    S = randn(rng, M, F)
    ix = rng.integers(0, N, M)
    out = to_t(base, dev)
    ret = scatter_add(to_t(S, dev), to_idx(ix, dev), N, out=out)
    assert ret is out
    np.testing.assert_allclose(out.cpu().numpy(), base + scatter_oracle(S, ix, N), **DT.tol)


def test_scatter_untouched_rows_are_zero(dev):
    S = np.ones((2, 3), DT.np)
    got = scatter_add(to_t(S, dev), to_idx([1, 1], dev), 5).cpu().numpy()
    assert np.all(got[[0, 2, 3, 4]] == 0)
    np.testing.assert_array_equal(got[1], [2, 2, 2])


def test_scatter_empty_inputs(dev):
    empty = to_t(np.zeros((0, 3)), dev)
    got = scatter_add(empty, to_idx([], dev), 5).cpu().numpy()
    assert got.shape == (5, 3) and np.all(got == 0)
    out = to_t(np.full((5, 3), 7.0), dev)  # accumulate nothing
    scatter_add(empty, to_idx([], dev), 5, out=out)
    assert np.all(out.cpu().numpy() == 7.0)
    assert scatter_add(empty, to_idx([], dev), 0).cpu().numpy().shape == (0, 3)


def test_scatter_non_compact_src(dev):
    rng = np.random.default_rng(15)
    Snp = randn(rng, 20, 6)
    St = to_t(np.ascontiguousarray(Snp.T), dev).permute(1, 0)
    ix = rng.integers(0, 7, 20)
    got = scatter_add(St, to_idx(ix, dev), 7).cpu().numpy()
    np.testing.assert_allclose(got, scatter_oracle(Snp, ix, 7), **DT.tol)


def test_scatter_does_not_mutate_inputs(dev):
    Snp = randn(np.random.default_rng(16), 6, 3)
    ix = np.array([0, 1, 1, 2, 2, 2])
    S, idx = to_t(Snp, dev), to_idx(ix, dev)
    scatter_add(S, idx, 3)
    np.testing.assert_array_equal(S.cpu().numpy(), Snp)
    np.testing.assert_array_equal(idx.cpu().numpy(), ix)


@pytest.mark.parametrize("bad", [[3], [-1], [0, 2, 3]])
def test_scatter_rejects_out_of_range_indices(dev, bad):
    S = to_t(np.ones((len(bad), 2)), dev)
    with pytest.raises(ValueError):
        scatter_add(S, to_idx(bad, dev), 3)


def test_scatter_argument_validation(dev):
    S = to_t(np.ones((3, 2)), dev)
    idx = to_idx([0, 1, 2], dev)
    with pytest.raises(ValueError):  # idx / src length
        scatter_add(S, to_idx([0, 1], dev), 3)
    with pytest.raises(ValueError):  # negative dim_size
        scatter_add(S, idx, -1)
    with pytest.raises(TypeError):
        scatter_add(S, idx, 3.0)
    with pytest.raises(TypeError):
        scatter_add(S, idx, True)
    with pytest.raises(TypeError):
        scatter_add(np.ones((3, 2), DT.np), idx, 3)
    with pytest.raises(ValueError):  # wrong out shape
        scatter_add(S, idx, 3, out=torch.empty((4, 2), device=dev, dtype=DT.torch))
    with pytest.raises(ValueError):  # out aliases src
        scatter_add(S, idx, 3, out=S)


def test_scatter_repeat_is_deterministic_on_non_atomic_devices(dev):
    rng = np.random.default_rng(17)
    S = randn(rng, 500, 8)
    ix = rng.integers(0, 10, 500)
    a = scatter_add(to_t(S, dev), to_idx(ix, dev), 10).cpu().numpy()
    b = scatter_add(to_t(S, dev), to_idx(ix, dev), 10).cpu().numpy()
    if dev.type == "cuda":  # float atomics: order not guaranteed
        np.testing.assert_allclose(a, b, **DT.tol)
    else:
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------- cross-op checks
def test_adjoint_identity(dev):
    """<gather(X, idx), Y> == <X, scatter_add(Y, idx, N)>: the backward-pass identity."""
    rng = np.random.default_rng(20)
    N, M, F = 40, 120, 6
    X = randn(rng, N, F)
    Y = randn(rng, M, F)
    ix = rng.integers(0, N, M)
    lhs = np.vdot(
        gather(to_t(X, dev), to_idx(ix, dev)).cpu().numpy().astype(np.float64), Y.astype(np.float64)
    )
    rhs = np.vdot(
        X.astype(np.float64),
        scatter_add(to_t(Y, dev), to_idx(ix, dev), N).cpu().numpy().astype(np.float64),
    )
    np.testing.assert_allclose(lhs, rhs, **DT.tol)


def _selection(ix, N, dev):
    M = len(ix)
    return from_coo(np.arange(M), ix, np.ones(M), (M, N), dev)


def test_gather_equals_spmm_with_selection_matrix(dev):
    rng = np.random.default_rng(21)
    N, M, F = 30, 70, 5
    X = randn(rng, N, F)
    ix = rng.integers(0, N, M)
    S = _selection(ix, N, dev)
    np.testing.assert_allclose(
        spmm(S, to_t(X, dev)).cpu().numpy(),
        gather(to_t(X, dev), to_idx(ix, dev)).cpu().numpy(),
        rtol=8 * DT.info.eps,
    )


def test_scatter_equals_spmm_with_transposed_selection(dev):
    rng = np.random.default_rng(22)
    N, M, F = 30, 90, 5
    Y = randn(rng, M, F)
    ix = rng.integers(0, N, M)
    S = _selection(ix, N, dev)
    np.testing.assert_allclose(
        spmm(S.T, to_t(Y, dev)).cpu().numpy(),
        scatter_add(to_t(Y, dev), to_idx(ix, dev), N).cpu().numpy(),
        **DT.tol,
    )
