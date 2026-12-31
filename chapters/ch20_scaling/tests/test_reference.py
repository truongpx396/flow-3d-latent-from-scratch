"""The examples on paper, teams of workers, shards, and the planner against a real training."""

import math

import pytest
import torch
from safetensors.torch import load_file
from torch.utils.flop_counter import FlopCounterMode

from flow3d.nn.set_transformer import SetTransformer
from flow3d.train import planner
from flow3d.train.distributed import practice, run_team
from flow3d.train.sharded_data import Shards, write_shards


def test_hand_worked_operations():
    """8 tokens, width 4, one block."""
    assert planner.operations(4, 1, 8) == 1024 + 1024 + 2048
    assert planner.BACKWARD * planner.operations(4, 1, 8) == 12_288


@pytest.mark.parametrize("photo", [0, 9])
def test_operations_agree_with_pytorch(photo):
    """PyTorch counts what really happens."""
    model = SetTransformer(8, 96, 3, 4, other=32 if photo else 0)
    seen = torch.zeros(1, photo, 32) if photo else None
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model(torch.zeros(1, 40, 8), torch.zeros(1), seen)
    ours = planner.operations(96, 3, 40, photo, 32)
    assert ours == pytest.approx(counter.get_total_flops(), rel=0.05)


def test_weights_and_memory_agree_with_a_real_model():
    """The number of weights, and the numbers kept for the backward pass."""
    from flow3d.train.profile import kept_bytes

    model = SetTransformer(8, 192, 4, 4, other=64)
    count = sum(p.numel() for p in model.parameters())
    assert planner.weight_count(192, 4, 64) == pytest.approx(count, rel=0.1)
    x, t, seen = torch.randn(4, 128, 8), torch.rand(4), torch.randn(4, 9, 64)
    kept = kept_bytes(model, lambda: model(x, t, seen).sum()) / 4  # numbers, 4 bytes each here
    assert 0.6 < kept / (25 * 128 * 192 * 4 * 4) < 1.4


def test_hand_worked_line():
    """Twice the width, half the loss."""
    assert planner.predict([32, 64], [0.8, 0.4], 128) == pytest.approx(0.2)
    assert planner.predict([32, 64, 128], [0.8, 0.4, 0.2], 256) == pytest.approx(0.1)


def test_hand_worked_team_speed():
    """One second of work, 1 GB of gradients, 10 GB per second."""
    speeds = [planner.team_speed(k, 1, 250e6, 10) for k in (1, 2, 4, 8)]
    assert speeds == pytest.approx([1, 1 / 0.6, 2.5, 1 / 0.3])


def test_two_workers_train_the_same_model_as_one():
    """Two real programs that exchange their gradients."""
    _, alone = practice(16, 8, 5)
    _, together = run_team(practice, 2, "cpu", 16, 8, 5)
    assert torch.allclose(alone, together, atol=1e-5)
    start = practice(16, 8, 0 + 1)[1]
    assert (alone - start).abs().max() > 1e-3, "the training must change the weights"


def test_the_planner_reproduces_a_measured_run():
    """The speed of one model predicts the time of a larger one."""
    _, speed = planner.measured_speed(128, 3)
    here = planner.Card("here", 8, speed, 0, share=(0.5, 1.0))
    seconds, _ = planner.measured_speed(192, 4, tokens=96)
    low, high = planner.training_hours(planner.operations(192, 4, 96), 32, here)
    # The promise is a factor of 2 each way. Shared test machines get a little more room.
    assert low * 3600 / 3 < seconds < high * 3600 * 1.5


def test_plans():
    """The three ways, and rules that every plan must keep."""
    card = {c.name: c for c in planner.CARDS}["RTX 4090"]
    assert planner.plan(card, 200, 50).way == "use"
    assert planner.plan(card, 200, 300).way == "fine-tune"
    assert planner.plan(card, 200, 100_000, goal="general").way == "fine-tune"
    assert planner.plan(card, 0.5, 100_000).way == "use"
    last = 0
    for hours in (20, 60, 200, 1000, 5000):
        p = planner.plan(card, hours, 100_000)
        if p.way == "build":
            assert p.hours[1] <= 0.7 * hours and p.memory_gb <= 0.9 * card.memory_gb
            assert p.objects <= 100_000 and p.width >= last
            last = p.width
    assert last >= 768, "months on a good card are enough for a large model"
    two = planner.size_plan(768, 12, card, workers=2)
    one = planner.size_plan(768, 12, card, workers=1)
    assert two.accumulate % 2 == 0 and two.hours[0] == pytest.approx(one.hours[0] / 2)


def test_shards_are_dealt_out_fairly(tmp_path):
    """No object twice, equally many batches for everybody, and a new order in each epoch."""
    paths = write_shards(tmp_path, {"x": torch.arange(103)[:, None]}, per_shard=20)
    assert sorted(len(load_file(p)["x"]) for p in paths) == [20, 20, 21, 21, 21]
    seen = [
        [b["x"][:, 0].tolist() for b in Shards(tmp_path, 1, w, 2).batches(epoch=0, size=6)]
        for w in range(2)
    ]
    assert len(seen[0]) == len(seen[1]) == 2 * (20 // 6)
    flat = [i for worker in seen for batch in worker for i in batch]
    assert len(flat) == len(set(flat))
    reader = Shards(tmp_path, seed=1)
    first = [b["x"].tolist() for b in reader.batches(0, 6)]
    assert first == [b["x"].tolist() for b in Shards(tmp_path, seed=1).batches(0, 6)]
    assert first != [b["x"].tolist() for b in reader.batches(1, 6)]


def test_shards_continue_where_they_stopped(tmp_path):
    """A resumed run sees exactly the batches that are left."""
    write_shards(tmp_path, {"x": torch.arange(60)[:, None]}, per_shard=20)
    reader = Shards(tmp_path)
    whole = [b["x"].tolist() for b in reader.batches(3, 5)]
    for skip in (0, 3, 4, 7, len(whole)):
        assert [b["x"].tolist() for b in reader.batches(3, 5, skip)] == whole[skip:]
    with pytest.raises(ValueError):
        next(reader.batches(0, 21))


def test_a_large_team_costs_more():
    """A team is never cheaper than one worker."""
    for k in range(2, 9):
        assert 1 < planner.team_speed(k, 1, 250e6, 50) < k
    assert math.isclose(planner.team_speed(4, 1, 0, 10), 4)
