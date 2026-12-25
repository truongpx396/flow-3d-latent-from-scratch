"""Attention by hand and against PyTorch, positions, and the parts of the transformer."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.nn.attention import Attention, attention
from flow3d.nn.conditioning import Clock, LabelTable, time_waves
from flow3d.nn.dit import Block, DiffusionTransformer
from flow3d.nn.positions import grid_positions


def test_hand_worked_attention():
    """One question to three tokens: shares 0.42, 0.16, 0.42, and the answer 20."""
    question = torch.tensor([[2.0, 0, 0, 0]])
    keys = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0]])
    values = torch.tensor([[10.0], [20], [30]])
    answer, shares = attention(question, keys, values)
    assert torch.allclose(shares, torch.tensor([[0.4223, 0.1554, 0.4223]]), atol=1e-4)
    assert answer.item() == pytest.approx(20.0, abs=1e-4)


def test_our_attention_matches_pytorch():
    q, k, v = torch.randn(3, 2, 4, 10, 8).unbind(0)
    assert torch.allclose(attention(q, k, v)[0], F.scaled_dot_product_attention(q, k, v), atol=1e-6)


def test_heads_match_pytorch():
    ours, theirs = Attention(32, 4), nn.MultiheadAttention(32, 4, batch_first=True)
    with torch.no_grad():
        theirs.in_proj_weight.copy_(torch.cat([ours.ask.weight, ours.tell.weight]))
        theirs.in_proj_bias.copy_(torch.cat([ours.ask.bias, ours.tell.bias]))
        theirs.out_proj.load_state_dict(ours.join.state_dict())
    x = torch.randn(2, 9, 32)
    assert torch.allclose(ours(x), theirs(x, x, x)[0], atol=1e-6)


def nudged(model):
    """A new model outputs zeros on purpose, so give it a small push first."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p += 0.05 * torch.randn_like(p)
    return model


def test_without_positions_the_order_does_not_matter():
    order = torch.randperm(27)
    x, t = torch.randn(2, 27, 6), torch.rand(2)
    blind = nudged(DiffusionTransformer(6, 48, 2, 4))
    assert torch.allclose(blind(x[:, order], t), blind(x, t)[:, order], atol=1e-5)
    seeing = nudged(DiffusionTransformer(6, 48, 2, 4, side=3))
    assert not torch.allclose(seeing(x[:, order], t), seeing(x, t)[:, order], atol=1e-2)


def test_grid_positions_are_all_different_and_neighbors_are_close():
    place = grid_positions(4, 128)
    assert place.shape == (64, 128)
    distance = torch.cdist(place, place) + torch.eye(64) * 9
    assert distance.min() > 0.1
    assert distance[0, 1] < distance[0, 3], "a neighbor looks more alike than a far token"


def test_time_waves_and_labels():
    assert time_waves(torch.tensor([0.0, 1.0]), 64).shape == (2, 64)
    assert Clock(48)(torch.rand(5)).shape == (5, 48)
    table = LabelTable(3, 48)
    assert table.nothing == 3 and table(torch.tensor([0, 3])).shape == (2, 48)


def test_a_new_block_changes_nothing():
    block, x = Block(48, 4, other=16), torch.randn(2, 5, 48)
    assert torch.equal(block(x, torch.randn(2, 48), torch.randn(2, 7, 16)), x)


def test_labels_and_other_tokens_change_the_answer():
    x, t = torch.randn(2, 8, 6), torch.rand(2)
    model = nudged(DiffusionTransformer(6, 48, 2, 4, side=2, labels=5))
    a = model(x, t, torch.tensor([0, 1]))
    assert not torch.allclose(a, model(x, t, torch.tensor([2, 1])))
    assert torch.allclose(model(x, t), model(x, t, torch.tensor([5, 5]))), "no label means nothing"
    model = nudged(DiffusionTransformer(6, 48, 2, 4, side=2, other=16))
    photo = torch.randn(2, 11, 16)
    assert not torch.allclose(model(x, t, photo), model(x, t, photo.flip(0)))


def test_overfits_one_batch():
    torch.manual_seed(0)
    model = DiffusionTransformer(6, 48, 2, 4, side=2)
    x, t, wanted = torch.randn(4, 8, 6), torch.rand(4), torch.randn(4, 8, 6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = F.mse_loss(model(x, t), wanted)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss < 0.02
