"""Every fast version must give the same answer as its simple version."""

import copy
import weakref

import pytest
import torch
import torch.nn as nn

from flow3d.core.settings import from_dict
from flow3d.nn.dit import DiffusionTransformer
from flow3d.train.accumulate import gradients_in_parts
from flow3d.train.buckets import size_batches, wasted
from flow3d.train.optim import Muon, even_out
from flow3d.train.precision import (
    LossScale,
    checkpoint_blocks,
    compile_problem,
    fast_format,
    lower_precision,
    with_speed,
)
from flow3d.train.precompute import fingerprint, remember
from flow3d.train.profile import Parts, kept_bytes, seconds


def small_net(tokens: int = 64) -> DiffusionTransformer:
    """A transformer that has already left its all-zero start."""
    torch.manual_seed(0)
    net = DiffusionTransformer(8, 48, 3, 4, side=round(tokens ** (1 / 3)))
    with torch.no_grad():
        for p in net.parameters():
            p += 0.02 * torch.randn_like(p)
    return net


def gradients(net) -> list[torch.Tensor]:
    return [p.grad.clone() for p in net.parameters()]


def test_memory_of_a_tiny_network_by_hand():
    """Batch 3, sizes 4 -> 8 -> 2. Every layer keeps its input: 12 + 24 + 6 numbers."""
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    assert sum(p.numel() for p in net.parameters()) == (4 * 8 + 8) + (8 * 2 + 2) == 58
    x = torch.randn(3, 4)
    assert kept_bytes(net, lambda: net(x).square().mean()) == (12 + 24 + 6) * 4


def test_counting_gives_the_memory_back():
    """Once it did not. On a graphics card with 16 GB, flow3d bench then ran out of memory."""
    weight, results = torch.nn.Linear(4, 4), []

    def forward():
        out = weight(torch.ones(2, 4)).exp()  # exp keeps its own result for the backward pass
        results.append(weakref.ref(out))
        return out.sum()

    assert kept_bytes(weight, forward) > 0
    assert results[0]() is None


def test_accumulated_steps_equal_one_large_batch():
    net, x, t = small_net(), torch.randn(10, 64, 8), torch.rand(10)

    def loss(rows):
        return net(x[rows], t[rows]).square().mean()

    loss(torch.arange(10)).backward()
    large = gradients(net)
    net.zero_grad()
    value = gradients_in_parts(loss, torch.arange(10), parts=3)  # parts of 4, 4 and 2
    assert value == pytest.approx(loss(torch.arange(10)).item(), rel=1e-5)
    for a, b in zip(large, gradients(net), strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_the_training_loop_accumulates_too():
    from flow3d.core.fit import add_gradients

    net, x = nn.Linear(3, 1), torch.randn(8, 3)
    net(x).square().mean().backward()
    large = gradients(net)
    net.zero_grad()
    add_gradients(net, lambda m, i: m(x[i * 2 : i * 2 + 2]).square().mean(), step=0, parts=4)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(large, gradients(net), strict=True))


def test_saved_features_equal_live_ones(tmp_path):
    encoder, x = nn.Linear(6, 4), torch.randn(20, 6)
    calls = []

    def encode():
        calls.append(1)
        with torch.no_grad():
            return {"features": encoder(x)}

    key = fingerprint(encoder, x)
    first = remember(tmp_path / "f.safetensors", key, encode)["features"]
    again = remember(tmp_path / "f.safetensors", key, encode)["features"]
    assert len(calls) == 1 and torch.equal(first, again) and torch.equal(again, encoder(x))
    with torch.no_grad():
        encoder.weight[0, 0] += 1  # the encoder was trained again
    assert fingerprint(encoder, x) != key
    new = remember(tmp_path / "f.safetensors", fingerprint(encoder, x), encode)["features"]
    assert len(calls) == 2 and torch.equal(new, encoder(x))


def test_built_in_attention_equals_the_simple_one():
    from flow3d.nn.attention import Attention, attention

    torch.manual_seed(0)
    layer, x = Attention(32, 4), torch.randn(2, 20, 32)
    q = layer.split(layer.ask(x))
    k, v = (layer.split(part) for part in layer.tell(x).chunk(2, -1))
    simple = layer.join(attention(q, k, v)[0].transpose(1, 2).flatten(2))
    assert torch.allclose(layer(x), simple, atol=1e-5)


def test_checkpointed_blocks_give_the_same_gradients_and_keep_less():
    net, x, t = small_net(), torch.randn(2, 64, 8), torch.rand(2)
    saving = checkpoint_blocks(copy.deepcopy(net))
    a = kept_bytes(net, lambda: net(x, t).square().mean())
    b = kept_bytes(saving, lambda: saving(x, t).square().mean())
    assert b < a / 3
    net(x, t).square().mean().backward()
    saving(x, t).square().mean().backward()
    for p, q in zip(gradients(net), gradients(saving), strict=True):
        assert torch.allclose(p, q, atol=1e-6)
    twin = copy.deepcopy(saving)  # a copy must use its own weights, not those of the first
    with torch.no_grad():
        for p in saving.parameters():
            p.zero_()
    assert torch.allclose(twin(x, t), net(x, t), atol=1e-6)


def test_lower_precision_is_close_and_the_weights_stay_exact():
    net, x, t = small_net(), torch.randn(2, 64, 8), torch.rand(2)
    with lower_precision("cpu", "bf16"):
        rough = net(x, t)
    assert rough.dtype == torch.bfloat16
    assert (rough.float() - net(x, t)).abs().max() < 0.05
    assert all(p.dtype == torch.float32 for p in net.parameters())
    with lower_precision("cpu", "fp32"):
        assert net(x, t).dtype == torch.float32


def test_the_loss_scale_repeats_a_step_with_an_infinite_gradient():
    net = torch.nn.Linear(4, 1)
    scale = LossScale("fp16")
    start = scale.value
    net(torch.ones(1, 4)).sum().backward()
    for p in net.parameters():
        p.grad.mul_(start)
    assert scale.restore(net)
    assert torch.allclose(net.weight.grad, torch.ones(1, 4))
    net.weight.grad[0, 0] = float("inf")
    assert not scale.restore(net) and scale.value == start / 2
    scale.value = 1.0
    assert scale.restore(net)  # a smaller factor cannot help, so training goes on as in fp32
    assert LossScale("fp32").restore(net) and LossScale("fp32").value == 1


def test_an_old_card_gets_fp16(monkeypatch):
    assert fast_format("cpu") == "fp32"
    for native, name in ((True, "bf16"), (False, "fp16")):
        monkeypatch.setattr(
            torch.cuda, "is_bf16_supported", lambda including_emulation=True, n=native: n
        )
        assert fast_format("cuda") == name


@pytest.mark.slow
def test_compiled_blocks_give_the_same_answer():
    problem = compile_problem()
    if problem:
        pytest.skip(problem)
    net, x, t = small_net(), torch.randn(2, 64, 8), torch.rand(2)
    before = net(x, t)
    speed = from_dict({"run": {"seed": 0}, "speed": {"compile": True}}).speed
    fast = with_speed(lambda model, step: model(x, t), speed)
    assert torch.allclose(fast(net, 0), before, atol=1e-5)
    assert torch.allclose(fast(net, 1), before, atol=1e-5)


def test_muon_step_equals_the_built_in_one():
    torch.manual_seed(0)
    for shape in ((12, 5), (5, 12), (8, 8)):
        mine = nn.Parameter(torch.randn(shape))
        theirs = nn.Parameter(mine.detach().clone())
        a = Muon([mine], lr=0.01, weight_decay=0.1)
        b = torch.optim.Muon([theirs], lr=0.01, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
        for _ in range(3):
            mine.grad = torch.randn(shape)
            theirs.grad = mine.grad.clone()
            a.step()
            b.step()
        # The built-in version calculates in half precision, so it is a little rougher.
        assert torch.allclose(mine, theirs, atol=2e-3)


def test_muon_uses_adamw_for_everything_that_is_no_matrix():
    torch.manual_seed(0)
    mine = nn.Parameter(torch.randn(7))
    theirs = nn.Parameter(mine.detach().clone())
    a = Muon([mine], lr=0.01, weight_decay=0.1)
    b = torch.optim.AdamW([theirs], lr=0.01, weight_decay=0.1)
    for _ in range(4):
        mine.grad = torch.randn(7)
        theirs.grad = mine.grad.clone()
        a.step()
        b.step()
    assert torch.allclose(mine, theirs, atol=1e-6)


def test_evened_out_matrices_push_equally_in_all_directions():
    torch.manual_seed(0)
    x = torch.randn(30, 10) @ torch.diag(torch.logspace(0, -2, 10))  # strong and weak directions
    before, after = (torch.linalg.svdvals(m) for m in (x, even_out(x)))
    assert before[0] / before[-1] > 50
    assert after[0] / after[-1] < 5


def test_batches_of_similar_size_waste_little():
    random = torch.Generator().manual_seed(0)
    sizes = torch.randint(50, 1000, (300,), generator=random).tolist()
    batches = size_batches(sizes, limit=8000, seed=0)
    assert sorted(i for b in batches for i in b) == list(range(300)), "each shape exactly once"
    assert all(len(b) * max(sizes[i] for i in b) <= 8000 for b in batches)
    plain = [list(range(i, min(i + 8, 300))) for i in range(0, 300, 8)]
    assert wasted(batches, sizes) < 0.1 < 0.3 < wasted(plain, sizes)
    assert batches == size_batches(sizes, limit=8000, seed=0)
    assert batches != size_batches(sizes, limit=8000, seed=1)
    with pytest.raises(ValueError, match="8000"):
        size_batches([9000], limit=8000, seed=0)


def test_the_stopwatch_finds_the_slow_part():
    parts = Parts()
    for _ in range(2):
        with parts("wait"):
            torch.randn(2000, 2000).sum()
        with parts("rest"):
            pass
    assert parts.slowest() == "wait" and parts.share("wait") > 0.9
    assert seconds(lambda: torch.randn(200, 200).sum(), tries=2) > 0


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_a_run_with_all_switches_can_be_resumed(tmp_path, name):
    """Speed-ups and optimizers must survive saving, stopping and resuming."""
    from flow3d.core.fit import fit
    from flow3d.core.runs import RunFolder

    raw = {"run": {"seed": 0}, "optim": {"name": name}, "speed": {"grad_checkpointing": True}}
    raw["train"] = {"overfit_first": False, "accumulate": 2}
    s = from_dict(raw)
    x, t = torch.randn(4, 64, 8), torch.rand(4)

    def loss(model, step):
        return (model(x, t) - x).square().mean()

    def train(folder, *steps):
        for count in steps:
            net = small_net()
            fit(folder, "generator", net, loss, s, count, "none", say=lambda text: None)
        return net

    whole = train(RunFolder.create(s, tmp_path / "a"), 6)
    # Learning rates depend on the number of steps, so both runs are told the same number.
    folder = RunFolder.create(s, tmp_path / "b")
    from flow3d.core.fit import TimeIsUp

    with pytest.raises(TimeIsUp):
        fit(folder, "generator", small_net(), loss, s, 6, "none", lambda text: None, stop_at=0.0)
    parts = train(folder, 6)
    for a, b in zip(whole.parameters(), parts.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)
