"""Guidance by hand, dropped photos, saved features, clean cut-outs, and one learned pair."""

import pytest
import torch

from flow3d.core.settings import from_dict
from flow3d.core.stages import Latent, build
from flow3d.data.background import border_mask, cut_out, frame
from flow3d.models.image_guidance import follow, photos_of
from flow3d.nn.image_encoder import DinoEncoder, TinyImageEncoder
from flow3d.simple.toy_furniture import ToyFurniture
from flow3d.train.optim import Muon
from flow3d.train.precompute import remember


def settings(**condition):
    return from_dict(
        {
            "run": {"seed": 0},
            "data": {"source": "toy_furniture", "train_shapes": 4, "test_shapes": 2},
            "autoencoder": {"name": "vecset", "latent_tokens": 8, "latent_channels": 4},
            "generator": {
                "name": "photo_flow",
                "width": 48,
                "layers": 2,
                "heads": 4,
                "predict": "velocity",
            },
            "condition": {"image_encoder": "scratch:tiny"} | condition,
        }
    )


def photo_flow(**condition):
    torch.manual_seed(0)
    model = build("generator", "photo_flow", settings(**condition))
    with torch.no_grad():  # fresh gates are zero and would hide the photo
        for weight in model.parameters():
            weight += 0.05 * torch.randn_like(weight)
    return model


def test_guidance_by_hand():
    without, with_photo = torch.tensor([2.0, 0.0]), torch.tensor([5.0, -1.0])
    assert follow(without, with_photo, 0.0).tolist() == [2, 0]
    assert follow(without, with_photo, 1.0).tolist() == [5, -1]
    assert follow(without, with_photo, 3.0).tolist() == [11, -3]


def test_a_dropped_photo_is_the_same_as_no_photo():
    photos, latent = torch.randint(0, 255, (3, 3, 64, 64)).byte(), Latent(torch.randn(3, 8, 4))
    model = photo_flow()
    model.drop_rate = 1.0  # hide every photo
    losses = []
    for seen in (photos, None):
        torch.manual_seed(5)
        if seen is None:
            torch.rand(3)  # the choice of photos to drop also draws three numbers
        losses.append(model.loss(latent, seen).item())
    assert losses[0] == pytest.approx(losses[1], abs=1e-6)
    awake = photo_flow(drop_rate=0.0)
    torch.manual_seed(5)
    assert abs(awake.loss(latent, photos).item() - losses[0]) > 1e-5, "a photo must matter"


def test_strength_zero_ignores_the_photo():
    model, photo = photo_flow().eval(), torch.randint(0, 255, (1, 3, 64, 64)).byte()
    model.strength = 0.0
    ignored = model.sample(photo, 1, 2).tokens
    model.strength = 1.0
    assert torch.allclose(ignored, model.sample(None, 1, 2).tokens, atol=1e-5)
    assert not torch.allclose(ignored, model.sample(photo, 1, 2).tokens, atol=1e-3)


def test_saved_features_equal_live_ones(tmp_path):
    torch.manual_seed(0)
    encoder = DinoEncoder(layers=1).eval()
    photos = torch.randint(0, 255, (2, 3, 224, 224)).byte()
    with torch.no_grad():
        live = encoder(photos)
        for _ in range(2):  # made once, then read from the file
            saved = remember(tmp_path / "f.safetensors", "a", lambda: {"x": encoder(photos)})
            assert torch.allclose(saved["x"], live)
    assert live.shape == (2, 65, 384), "one token for the whole picture, and 8 x 8 for its parts"


def test_tiny_encoder_sees_where_things_are():
    torch.manual_seed(0)
    encoder, photo = TinyImageEncoder(48).eval(), torch.zeros(2, 3, 64, 64).byte()
    photo[0, :, :8, :8], photo[1, :, -8:, -8:] = 255, 255
    a, b = encoder(photo)
    assert a.shape == (64, 48) and (a - b)[0].norm() > 0.5 and (a - b)[27].norm() < 0.5


def test_plain_background_is_removed_but_not_light_parts_inside():
    picture = torch.ones(40, 40, 3)
    picture[10:30, 10:30] = torch.tensor([0.8, 0.1, 0.1])
    picture[16:24, 16:24] = 1.0  # as white as the background, but enclosed by the object
    mask = border_mask(picture)
    assert mask.sum() == 400 and mask[20, 20] and not mask[5, 5]


def test_a_ready_made_mask_wins():
    picture = torch.rand(20, 20, 4)
    picture[..., 3] = 0.0
    picture[5:9, 5:15, 3] = 1.0
    assert torch.equal(cut_out(picture)[..., 3], picture[..., 3])


def test_an_uneven_background_needs_the_other_tool():
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="BiRefNet"):
        cut_out(torch.rand(30, 30, 3), tool="plain")


def test_framing_ignores_place_and_size():
    small, large = torch.zeros(100, 100, 4), torch.zeros(80, 80, 4)
    small[60:70, 5:25] = torch.tensor([1.0, 0, 0, 1])
    large[20:60, 0:80] = torch.tensor([1.0, 0, 0, 1])
    a, b = frame(small, 64), frame(large, 64)
    assert a.shape == (3, 64, 64) and (a - b).abs().mean() < 0.04
    assert torch.allclose(a[:, 0, 0], torch.full((3,), 0.5)), "grey around the object"
    with pytest.raises(ValueError, match="empty"):
        frame(torch.zeros(10, 10, 4), 64)


def test_photos_vary_in_view_light_and_color():
    meshes = ToyFurniture(settings()).meshes("test")
    photos = photos_of(meshes, count=3, size=64, seed=0)
    assert photos.shape == (2, 3, 3, 64, 64) and photos.dtype == torch.uint8
    assert torch.equal(photos, photos_of(meshes, count=3, size=64, seed=0))
    assert (photos[0, 0].float() - photos[0, 1].float()).abs().mean() > 1


def test_overfits_one_pair():
    model = photo_flow(drop_rate=0.0)
    photos = torch.zeros(2, 3, 64, 64).byte()
    photos[0, :, :30], photos[1, :, 30:] = 255, 255
    target, optimizer = torch.randn(2, 8, 4), Muon(model.parameters(), lr=5e-3)
    for step in range(250):
        for group in optimizer.param_groups:
            group["lr"] = 5e-3 * (1 - 0.95 * step / 250)
        loss = model.loss(Latent(target.repeat(8, 1, 1)), photos.repeat(8, 1, 1, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    made = model.eval().sample(photos, 0, 2).tokens
    gap = torch.cdist(made, target[:, None].flatten(1, 2)).min(dim=-1).values.mean()
    swapped = torch.cdist(made, target.flip(0)).min(dim=-1).values.mean()
    assert gap < 0.6 * swapped, "each photo must lead to its own shape"
