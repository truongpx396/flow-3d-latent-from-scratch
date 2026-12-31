"""The training loop goes on exactly where a stopped run ended."""

import pytest
import torch
import torch.nn as nn

from flow3d.core.fit import _same_order
from flow3d.train.optim import Muon


@pytest.mark.parametrize("make", [torch.optim.AdamW, Muon])
def test_notes_of_the_optimizer_keep_the_memory_order_of_their_weights(make):
    """Otherwise a computer may round the last digit in another way after a break."""
    weight = nn.Parameter(torch.randn(4, 5, 3, 3, 3).permute(0, 4, 3, 2, 1))
    weight.grad = torch.randn_like(weight)
    optimizer = make([weight], lr=0.01)
    optimizer.step()
    fresh = {k: v for k, v in optimizer.state[weight].items() if v.shape == weight.shape}
    assert fresh and all(v.stride() == weight.stride() for v in fresh.values())
    saved = optimizer.state_dict()
    saved["state"][0] = {k: v.contiguous().clone() for k, v in saved["state"][0].items()}
    optimizer.load_state_dict(saved)
    _same_order(optimizer)
    for name, value in fresh.items():
        again = optimizer.state[weight][name]
        assert again.stride() == weight.stride() and torch.equal(again, value)
