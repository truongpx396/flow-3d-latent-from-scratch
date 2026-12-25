"""Slopes by hand, and our loop against a plain PyTorch loop."""

import pytest
import torch
import torch.nn as nn

from flow3d.core.runs import RunFolder
from flow3d.core.settings import from_dict
from flow3d.train.loop import train


def test_hand_worked_slope_and_update():
    """One input 2, target 6, weight 1: slope -16, new weight 2.6, new loss 0.64."""
    w = torch.tensor(1.0, requires_grad=True)
    loss = (w * 2 - 6) ** 2
    loss.backward()
    assert (loss.item(), w.grad.item()) == (16.0, -16.0)
    with torch.no_grad():
        w -= 0.1 * w.grad
    assert w.item() == pytest.approx(2.6)
    assert ((w * 2 - 6) ** 2).item() == pytest.approx(0.64, abs=1e-5)


def small_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))


def sum_loss(model, step):
    x = torch.randn(32, 3, generator=torch.Generator().manual_seed(step))
    return ((model(x)[:, 0] - x.sum(1)) ** 2).mean()


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))


def test_our_loop_matches_a_plain_loop():
    ours, plain = small_net(), small_net()
    losses = train(ours, sum_loss, steps=25, lr=0.01)
    optimizer, expected = torch.optim.AdamW(plain.parameters(), lr=0.01), []
    for step in range(25):
        loss = sum_loss(plain, step)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        expected.append(loss.item())
    assert losses == expected and same(ours, plain)


def test_overfits_one_batch():
    model = small_net()
    losses = train(model, lambda m, step: sum_loss(m, 0), steps=400, lr=0.02)
    assert losses[-1] < 0.001 * losses[0]


def test_interrupted_run_continues_exactly(tmp_path):
    def new_folder(name):
        folder = RunFolder.create(from_dict({"run": {"seed": 0, "name": name}}), tmp_path)
        folder.set_state("running")
        return folder

    whole, broken, resumed = small_net(), small_net(), small_net()
    all_losses = train(whole, sum_loss, 30, 0.01, folder=new_folder("a"), save_every=7)

    def power_cut(model, step):
        if step == 16:
            raise RuntimeError("power cut")
        return sum_loss(model, step)

    folder = new_folder("b")
    with pytest.raises(RuntimeError, match="power cut"):
        train(broken, power_cut, 30, 0.01, folder=folder, save_every=7)
    rest = train(resumed, sum_loss, 30, 0.01, folder=folder, save_every=7)
    assert len(rest) == 16, "it continues from step 14, the last save before the cut"
    assert rest == all_losses[14:] and same(whole, resumed)
