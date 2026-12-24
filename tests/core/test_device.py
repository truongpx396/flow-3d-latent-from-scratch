"""Seeds and devices."""

import pytest
import torch

from flow3d.core.device import pick_device, seeded


def test_seeded_sources_repeat_and_differ():
    a, b, c = (torch.rand(4, generator=seeded(*n)) for n in ((1, 2), (1, 2), (2, 1)))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_unknown_device_is_refused():
    assert pick_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="choose auto"):
        pick_device("tpu")
