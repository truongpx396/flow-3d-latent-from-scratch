"""Seeds and devices."""

from types import SimpleNamespace

import pytest
import torch

from flow3d.cli import bench
from flow3d.core.device import pick_device, seeded
from flow3d.core.pipeline import choose_device


def test_seeded_sources_repeat_and_differ():
    a, b, c = (torch.rand(4, generator=seeded(*n)) for n in ((1, 2), (1, 2), (2, 1)))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_unknown_device_is_refused():
    assert pick_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="choose auto"):
        pick_device("tpu")


def test_a_variable_moves_small_runs_to_another_device(monkeypatch):
    small = SimpleNamespace(run=SimpleNamespace(size="smoke"))
    monkeypatch.delenv("FLOW3D_DEVICE", raising=False)
    assert choose_device("auto", small).type == "cpu"
    monkeypatch.setenv("FLOW3D_DEVICE", "tpu")
    with pytest.raises(ValueError, match="choose auto"):
        choose_device("auto", small)
    assert choose_device("cpu", small).type == "cpu"  # a device that you name always wins


@pytest.mark.parametrize(("gigabytes", "size"), [(25.8, "large"), (15.6, "medium"), (8.6, "small")])
def test_bench_chooses_a_size_that_fits_on_the_card(monkeypatch, gigabytes, size):
    """A card with 24 GB, a free T4 with 16 GB, and a small card."""
    card = SimpleNamespace(total_memory=gigabytes * 1e9)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: card)
    assert bench.fitting_size(torch.device("cuda")) == size
    assert bench.fitting_size(torch.device("cpu")) == "small"
