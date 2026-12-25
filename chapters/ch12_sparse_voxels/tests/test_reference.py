"""Neighbors by hand, and every sparse tool against its dense version."""

import pytest
import torch
import torch.nn as nn

from flow3d.models.sparse.attention import SparseAttention, from_rows, to_rows
from flow3d.models.sparse.ops import AROUND, SparseConv, children, down, neighbors, up
from flow3d.models.sparse.tensor import Sparse, from_dense, to_dense
from flow3d.simple.toy_furniture import furniture_grids, random_furniture


def toys(n=16, count=3, channels=5):
    """Random values on the active cells of toy furniture."""
    grids = furniture_grids(random_furniture(count, 0), n)
    keep = grids.abs() < 1 / n
    torch.manual_seed(0)
    x = from_dense(grids[:, None], keep)
    return x.put(torch.randn(len(x), channels)), keep


def well_formed(x: Sparse) -> bool:
    """Sorted by object, x, y and z, without duplicates, and inside the cube."""
    rows = [tuple(r) for r in x.cells.tolist()]
    inside = (x.cells[:, 1:] >= 0).all() and (x.cells[:, 1:] < x.size).all()
    return rows == sorted(set(rows)) and bool(inside)


def test_neighbors_on_paper():
    """The grid of 4 x 4 cells from "Work it out on paper". It lies in the layer z = 0."""
    flat = torch.tensor([[0, 0, 3, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 3, 2, 0]])
    x = Sparse(flat, torch.zeros(4, 1), 4, 1)
    steps = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0]])
    missing = 4
    assert neighbors(x, steps)[1].tolist() == [1, 2, missing, missing], "(1, -1) does not exist"
    assert neighbors(x, steps)[0].tolist() == [0, missing, missing, missing]
    assert neighbors(x, steps)[2].tolist() == [2, missing, missing, 1]


def test_neighbors_agree_with_a_search_through_all_cells():
    x, _ = toys(8)
    near = neighbors(x)
    place = {tuple(c): i for i, c in enumerate(x.cells.tolist())}
    for i, (b, *cell) in enumerate(x.cells.tolist()):
        wanted = [(b, *(c + s for c, s in zip(cell, step))) for step in AROUND.tolist()]
        assert near[i].tolist() == [place.get(w, len(x)) for w in wanted]


def test_the_list_must_be_sorted_and_without_duplicates():
    cells = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 0]])
    with pytest.raises(ValueError, match="sorted"):
        Sparse(cells, torch.zeros(2, 1), 4, 1)
    with pytest.raises(ValueError, match="repeat"):
        Sparse.of(torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 1), 4, 1)
    assert Sparse.of(cells, torch.tensor([[1.0], [2.0]]), 4, 1).values[:, 0].tolist() == [2, 1]


def test_round_trip_and_counts():
    x, keep = toys()
    assert well_formed(x) and torch.equal(from_dense(to_dense(x), keep).values, x.values)
    assert x.counts().tolist() == keep.flatten(1).sum(1).tolist()


def test_convolution_agrees_with_the_dense_one():
    x, keep = toys()
    layer, dense = SparseConv(5, 7), nn.Conv3d(5, 7, 3, padding=1)
    dense.weight.data, dense.bias.data = layer.weight.data.movedim(-1, 1), layer.bias.data
    ours, theirs = layer(x), dense(to_dense(x)).movedim(1, -1)[keep]
    assert torch.equal(ours.cells, x.cells) and torch.allclose(ours.values, theirs, atol=1e-5)
    shared = layer(x, neighbors(x))
    assert torch.equal(shared.values, ours.values)


def test_down_agrees_with_dense_averages():
    x, keep = toys()
    small = down(x)
    assert well_formed(small) and small.size == 8
    total = nn.functional.avg_pool3d(to_dense(x), 2) * 8
    count = nn.functional.avg_pool3d(keep[:, None].float(), 2) * 8
    there = count[:, 0] > 0
    assert torch.equal(small.cells, there.nonzero())
    assert torch.allclose(small.values, (total / count).movedim(1, -1)[there], atol=1e-5)


def test_up_agrees_with_repeated_cells():
    x, keep = toys()
    small = down(x)
    fine = up(small, children(small, x))
    assert well_formed(fine) and torch.equal(fine.cells, x.cells)
    big = to_dense(small)
    for axis in (2, 3, 4):
        big = big.repeat_interleave(2, axis)
    assert torch.equal(fine.values, big.movedim(1, -1)[keep])
    everything = up(small, torch.ones(len(small), 8, dtype=torch.bool))
    assert well_formed(everything) and len(everything) == 8 * len(small)


def test_attention_agrees_with_one_object_at_a_time():
    x, _ = toys(8, channels=8)
    torch.manual_seed(1)
    layer = SparseAttention(8, 2)
    alone = [layer.look(x.values[x.cells[:, 0] == b][None])[0] for b in range(3)]
    assert torch.allclose(layer(x).values, torch.cat(alone), atol=1e-6)
    rows, real = to_rows(x)
    assert torch.equal(from_rows(rows, real, x).values, x.values)


def test_an_object_without_cells_does_no_harm():
    x, _ = toys(8, channels=8)
    x = Sparse(x.cells[x.cells[:, 0] != 1], x.values[x.cells[:, 0] != 1], 8, 3)
    assert x.counts()[1] == 0
    assert SparseAttention(8, 2)(x).values.isfinite().all()
    assert down(x).counts()[1] == 0


def test_gradients_flow():
    x, _ = toys(8, channels=4)
    layer = SparseConv(4, 4)
    small = down(layer(x))
    up(small, children(small, x)).values.square().sum().backward()
    assert layer.weight.grad.abs().sum() > 0


@pytest.mark.gpu
def test_flexgemm_gives_the_same_numbers():
    """The optional fast version. Install it by hand: https://github.com/JeffreyXiang/FlexGEMM"""
    fast = pytest.importorskip("flex_gemm.ops.spconv")
    x, _ = toys(32, channels=16)
    layer = SparseConv(16, 16).cuda()
    x = Sparse(x.cells.cuda(), x.values.cuda(), x.size, x.batch)
    shape = torch.Size([x.batch, 16, *(x.size,) * 3])
    cells = x.cells.int().contiguous()
    theirs, _ = fast.sparse_submanifold_conv3d(x.values, cells, shape, layer.weight, layer.bias)
    assert torch.allclose(layer(x).values, theirs, atol=1e-3)
