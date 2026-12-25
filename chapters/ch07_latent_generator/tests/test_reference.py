"""One flow step by hand, and the generator as a part that can be swapped."""

import pytest
import torch

from flow3d.core.pipeline import Pipeline, open_run
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import Latent, build
from flow3d.flow.paths import mix, velocity_target


def settings(autoencoder="dense", generator="dense_flow", **more):
    a = {"name": autoencoder, "width": 16}
    if autoencoder == "dense":
        a["latent_channels"] = 8
    raw = {
        "run": {"seed": 0},
        "data": {"train_shapes": 24, "test_shapes": 8},
        "autoencoder": a,
        "generator": {"name": generator, "width": 48, "layers": 2, "heads": 4},
        "train": {"steps": 4, "autoencoder_steps": 4, "batch_size": 8, "overfit_first": False},
        "sample": {"steps": 3, "count": 2},
    }
    for section, values in more.items():
        raw[section] |= values
    return from_dict(raw)


def test_hand_worked_step():
    """A latent of two numbers: mix, step, and scale back."""
    noise, data = torch.tensor([[1.0, -1.0]]), torch.tensor([[3.0, 1.0]])
    x = mix(noise, data, torch.tensor([0.5]))
    assert x.tolist() == [[2.0, 0.0]]
    assert velocity_target(noise, data).tolist() == [[2.0, 2.0]]
    end = x + 0.5 * torch.tensor([[1.8, 2.2]])
    assert torch.allclose(end, torch.tensor([[2.9, 1.1]]))
    latent = Latent(end, mean=torch.tensor([1.0, 0.0]), std=torch.tensor([0.5, 2.0]))
    assert torch.allclose(latent.raw(), torch.tensor([[2.45, 2.2]]))


@pytest.mark.parametrize("autoencoder", ["simple", "dense"])
@pytest.mark.parametrize("generator", ["simple", "dense_flow"])
def test_parts_can_be_swapped_with_settings_only(tmp_path, autoencoder, generator):
    folder = RunFolder.create(settings(autoencoder, generator), tmp_path)
    report = Pipeline(folder, "cpu", say=lambda text: None).run()
    assert report["generator"]["samples"] == 2
    assert folder.state == "done"


def test_sampling_is_repeatable(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)
    pipeline = Pipeline(folder, "cpu", say=lambda text: None)
    pipeline.run()
    first, again = pipeline.sample(5, 3)[0].values, pipeline.sample(5, 3)[0].values
    assert torch.equal(first, again)
    assert not torch.equal(first, pipeline.sample(6, 3)[0].values)
    reopened = open_run(folder.path, "cpu").sample(5, 3)[0].values
    assert torch.allclose(first, reopened, atol=1e-5)


@pytest.mark.parametrize("predict", ["velocity", "clean"])
def test_overfits_one_latent(predict):
    torch.manual_seed(0)
    model = build("generator", "dense_flow", settings(generator="dense_flow"))
    model.predict, model.steps = predict, 20
    one = Latent(torch.randn(1, 64, 8))
    batch = one.with_tokens(one.tokens.expand(16, -1, -1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(250):
        loss = model.loss(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    made = model.eval().sample(None, seed=1, count=2).tokens
    assert (made - one.tokens).abs().mean() < 0.35, "every noise should lead to the one latent"


def test_token_count_must_be_a_cube():
    s = settings()
    s.autoencoder.latent_tokens = 60
    with pytest.raises(SettingsError, match="cube"):
        build("generator", "dense_flow", s)
