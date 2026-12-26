"""Tokens without order: one step by hand, shuffling, padding, and growing sets."""

import torch

from flow3d.core.settings import from_dict
from flow3d.core.stages import Latent, build
from flow3d.flow.sampler import euler
from flow3d.models.vecset_flow import vectors_now
from flow3d.nn.set_transformer import SetTransformer
from flow3d.train.optim import Muon


def flow(tokens=8, grow_from=0, predict="velocity"):
    torch.manual_seed(0)
    settings = from_dict(
        {
            "run": {"seed": 0},
            "autoencoder": {"name": "vecset", "latent_tokens": tokens, "latent_channels": 4},
            "generator": {
                "name": "vecset_flow",
                "width": 32,
                "layers": 2,
                "heads": 4,
                "predict": predict,
                "grow_from": grow_from,
            },
        }
    )
    model = build("generator", "vecset_flow", settings)
    awake(model)
    return model


def awake(model) -> None:
    """Fresh gates are zero and hide mistakes, so give every weight a value."""
    with torch.no_grad():
        for weight in model.parameters():
            weight += 0.05 * torch.randn_like(weight)


def test_one_step_by_hand():
    def to_the_middle(x, t, condition=None):
        return x.mean(dim=1, keepdim=True) - x

    tokens = torch.tensor([[[1.0], [5.0]]])
    assert to_the_middle(tokens, 0).flatten().tolist() == [2, -2]
    half = tokens + 0.5 * to_the_middle(tokens, 0)
    assert half.flatten().tolist() == [2, 4]
    swapped = euler(to_the_middle, tokens.flip(1), 2)
    assert torch.equal(swapped, euler(to_the_middle, tokens, 2).flip(1))


def test_shuffled_tokens_give_the_shuffled_answer():
    model, x, t = flow(), torch.randn(3, 8, 4), torch.rand(3)
    order = torch.randperm(8)
    a = model.velocity(x, t)[:, order]
    assert torch.allclose(a, model.velocity(x[:, order], t), atol=1e-5)
    assert a.abs().max() > 0.01, "the network must be awake for this test"


def test_padding_is_ignored():
    torch.manual_seed(0)
    net = SetTransformer(4, 32, 2, 4)
    awake(net)
    x, t = torch.randn(2, 8, 4), torch.rand(2)
    real = torch.ones(2, 8, dtype=torch.bool)
    real[0, 5:] = False
    a = net(x, t, real=real)
    noisy = torch.where(real[..., None], x, 100.0)
    assert torch.allclose(a[real], net(noisy, t, real=real)[real], atol=1e-5)
    assert torch.allclose(a[0, :5], net(x[:1, :5], t[:1])[0], atol=1e-5), "as if it were shorter"


def test_padding_does_not_count_in_the_loss():
    model = flow()
    tokens, mask = torch.randn(2, 8, 4), torch.ones(2, 8, dtype=torch.bool)
    mask[:, 6:] = False
    losses = []
    for fill in (0.0, 50.0):
        torch.manual_seed(3)
        filled = torch.where(mask[..., None], tokens, fill)
        losses.append(model.loss(Latent(filled, mask=mask)).item())
    assert abs(losses[0] - losses[1]) < 1e-4


def test_the_set_grows():
    counts = [vectors_now(p, 16, 64) for p in (0, 0.49, 0.5, 0.74, 0.75, 1.0)]
    assert counts == [16, 16, 32, 32, 64, 64]
    assert vectors_now(0.0, 0, 64) == 64 and vectors_now(0.1, 64, 64) == 64
    assert vectors_now(0.6, 100, 512) == 200 and vectors_now(1.0, 100, 512) == 512
    model, seen = flow(grow_from=2), []
    model.velocity = lambda x, t, *rest: seen.append(x.shape[1]) or torch.zeros_like(x)
    for model.progress in (0.0, 0.6, 1.0):
        model.loss(Latent(torch.randn(3, 8, 4)))
    assert seen == [2, 4, 8]


def test_same_seed_same_shapes():
    model = flow().eval()
    a, b, c = (model.sample(None, seed, 3).tokens for seed in (5, 5, 6))
    assert a.shape == (3, 8, 4) and torch.equal(a, b) and not torch.allclose(a, c)


def test_overfits_one_latent():
    for predict in ("velocity", "clean"):
        model, target = flow(predict=predict), torch.randn(1, 8, 4)
        optimizer = Muon(model.parameters(), lr=5e-3)
        for step in range(300):
            for group in optimizer.param_groups:
                group["lr"] = 5e-3 * (1 - 0.95 * step / 300)
            loss = model.loss(Latent(target.expand(16, -1, -1)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        made = model.eval().sample(None, 0, 2).tokens
        # A set has no order, so every made token must lie close to some token of the target.
        gap = torch.cdist(made, target.expand(2, -1, -1)).min(dim=-1).values
        assert gap.mean() < 0.6 * torch.cdist(target[0], target[0]).mean(), predict
