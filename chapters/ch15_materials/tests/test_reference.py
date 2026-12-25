"""One light by hand, linear colors everywhere, paint on the same cells, one object by heart."""

import json
import math
import struct
import sys
from pathlib import Path

import pytest
import torch

from flow3d.core.conventions import linear_to_srgb, srgb_to_linear
from flow3d.core.pictures import view_axes
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict, load
from flow3d.core.stages import build
from flow3d.geometry.lighting import color_error, develop, light_up, matte_and_shine, take_photo
from flow3d.geometry.marching_cubes import marching_cubes
from flow3d.models.sparse.material_autoencoder import (
    PaintedBand,
    paint_of,
    squeeze_colors,
    stretch_colors,
)
from flow3d.train.optim import Muon

UP = torch.tensor([[0.0, 1.0, 0.0]])
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/packs")]


def settings(**changes):
    """A tiny three-stage model for grids with 32 cells per side."""
    raw = {
        "run": {"name": "t", "size": "smoke", "seed": 0},
        "data": {"source": "painted_furniture", "grid": 32, "train_shapes": 8, "test_shapes": 4},
        "autoencoder": {"name": "materials", "latent_channels": 8, "width": 48},
        "structure": {"grid": 4, "latent_grid": 2, "width": 48, "layers": 2, "heads": 4},
        "generator": {"name": "three_stage", "width": 64, "layers": 2, "heads": 4},
        "condition": {"image_encoder": "scratch:tiny"},
        "train": {"steps": 2, "autoencoder_steps": 2, "batch_size": 4, "overfit_first": False},
        "sample": {"steps": 5, "count": 2, "guidance": 2.0},
    }
    for path, value in changes.items():
        section, key = path.split("__")
        raw[section][key] = value
    return from_dict(raw)


@pytest.fixture(scope="module")
def toys():
    """Four painted objects."""
    return build("shape_source", "painted_furniture", settings()).items("test")


def lamp_at(degrees: float) -> torch.Tensor:
    """A direction that is tilted away from straight up."""
    a = math.radians(degrees)
    return torch.tensor([[math.sin(a), math.cos(a), 0.0]])


def test_one_light_by_hand():
    """The red cloth from "Work it out on paper": half of the light arrives at 60 degrees."""
    cloth = torch.tensor([[0.50, 0.04, 0.04, 1.0, 0.0]])
    matte, _ = matte_and_shine(cloth, UP, UP, lamp_at(60))
    # The shine takes a small part of the light first: 4%, and a little more at an angle.
    assert torch.allclose(matte, 0.5 * cloth[:, :3], rtol=0.05)
    assert [round(v, 2) for v in linear_to_srgb(torch.tensor([0.25, 0.02])).tolist()] == [0.54, 0.15]
    behind, shine = matte_and_shine(cloth, UP, UP, lamp_at(120))
    assert behind.abs().max() == 0 and shine.abs().max() == 0, "no light from behind"


def test_the_shine_follows_the_standard():
    """The same formulas once more, with single numbers and other names (glTF 2.0, appendix B)."""
    color, rough, metal = 0.7, 0.4, 1.0
    n, v, light = (0.0, 1.0), (math.sin(0.3), math.cos(0.3)), (math.sin(-0.6), math.cos(-0.6))
    h = [a + b for a, b in zip(v, light, strict=True)]
    h = [a / math.hypot(*h) for a in h]

    def d(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    alpha2 = (rough * rough) ** 2
    distribution = alpha2 / (math.pi * (d(n, h) ** 2 * (alpha2 - 1) + 1) ** 2)
    g_light = d(n, light) * math.sqrt(d(n, v) ** 2 * (1 - alpha2) + alpha2)
    g_view = d(n, v) * math.sqrt(d(n, light) ** 2 * (1 - alpha2) + alpha2)
    visible = 0.5 / (g_light + g_view)
    fresnel = color + (1 - color) * (1 - d(v, h)) ** 5
    wanted = math.pi * distribution * visible * fresnel * d(n, light)

    paint = torch.tensor([[color, color, color, rough, metal]])
    three = [torch.tensor([[a[0], a[1], 0.0]]) for a in (n, v, light)]
    matte, shine = matte_and_shine(paint, *three)
    assert shine[0, 0].item() == pytest.approx(wanted, rel=1e-4)
    assert matte.abs().max() == 0, "metal has no matte part"


def test_colors_are_converted_only_when_saving(toys):
    """Twice the light gives twice the number. Only `develop` makes sRGB."""
    paint = torch.tensor([[0.3, 0.2, 0.1, 0.6, 0.0]])
    direction, dark = (20.0, 50.0), (0.0, 0.0, 0.0)
    one = light_up(paint, UP, UP, (direction, (0.4, 0.4, 0.4), dark))
    two = light_up(paint, UP, UP, (direction, (0.8, 0.8, 0.8), dark))
    assert torch.allclose(two, 2 * one)

    mesh = marching_cubes(toys.values[0])
    photo = take_photo(mesh, lambda p: torch.full((len(p), 5), 0.2), size=32)
    seen = photo[..., 3] > 0
    saved = develop(photo)
    assert saved.dtype == torch.uint8 and seen.any() and (~seen).any()
    again = srgb_to_linear(saved[seen].float() / 255)
    assert torch.allclose(again, photo[..., :3][seen].clamp(0, 1), atol=0.01)


def test_photo_points_lie_on_the_surface(toys):
    """`take_photo` must ask for paint exactly where the camera looks."""
    asked = []

    def paint_at(points):
        asked.append(points)
        return torch.zeros(len(points), 5)

    take_photo(marching_cubes(toys.values[0]), paint_at, turn=-50.0, tilt=12.0, size=64)
    assert toys[0].distance(asked[0][None]).abs().max() < 1 / 32, "at most one cell away"


def test_paint_comes_back_at_every_spot(toys):
    """Save the paint on the bricks, and ask for it at the same places."""
    coder = build("autoencoder", "materials", settings())
    band = coder.shape.band(toys)
    paint = paint_of(toys, band)
    field = PaintedBand(band, paint)
    row = int((band.cells[:, 0] == 2).nonzero()[0])
    for corner in ((0, 0, 0), (0, 1, 0), (1, 0, 1)):
        spot = 2 * band.cells[row, 1:] + torch.tensor(corner)
        place = ((spot + 0.5) / 16 - 0.5).expand(4, 1, 3)
        number = corner[0] * 4 + corner[1] * 2 + corner[2]
        assert torch.equal(field.materials(place)[2, 0], paint.values[row].view(8, 5)[number])
        assert torch.allclose(field.materials(place)[2, 0], toys.materials(place)[2, 0])
    far = field.materials(torch.full((4, 3, 3), 0.49))
    assert far.shape == (4, 3, 5) and far.isfinite().all(), "outside: the nearest spot"
    points = torch.rand(4, 50, 3) - 0.5
    swapped = field[torch.tensor([3, 1])].to("cpu")
    assert torch.equal(swapped.materials(points[[3, 1]]), field.materials(points)[[3, 1]])


def test_materials_stay_in_range():
    wild = 5 * torch.randn(20, 40)
    values = stretch_colors(wild)
    assert values.min() >= 0 and values.max() <= 1
    normal = torch.rand(20, 40)
    assert torch.allclose(stretch_colors(squeeze_colors(normal)), normal, atol=1e-5)


def test_the_photos_belong_to_the_objects(toys):
    views = toys.extra["views"]
    assert views.shape == (4, 2, 80, 80, 4) and views.dtype == torch.uint8
    assert (toys.materials(torch.zeros(4, 1, 3)) <= 1).all()
    assert type(toys[1]) is type(toys) and len(toys[1]) == 1


def test_color_error():
    grey = torch.cat([torch.full((8, 8, 3), 0.2), torch.ones(8, 8, 1)], dim=-1)
    red = grey.clone()
    red[..., 1:3] = 0.02
    assert color_error(grey, grey) == 0
    assert color_error(grey, red) > 20


def test_painting_never_changes_the_shape(toys):
    model = build("generator", "three_stage", settings()).eval()
    coder = build("autoencoder", "materials", settings())
    with torch.no_grad():
        latent = coder.encode(toys)
        made = model.paint.sample(latent, 0)
    assert latent.tokens.shape[-1] == 16
    assert torch.equal(made.tokens[..., :8], latent.tokens[..., :8])
    assert not torch.equal(made.tokens[..., 8:], latent.tokens[..., 8:])


def test_wrong_settings_give_a_clear_message():
    with pytest.raises(SettingsError, match="needs autoencoder.name"):
        build("generator", "three_stage", settings(autoencoder__name="sparse"))


def train(model, loss, steps: int) -> None:
    """A short training with a falling learning rate."""
    optimizer = Muon(model.parameters(), lr=1e-2)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 1e-2 * (1 - 0.95 * step / steps)
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    model.eval()


def test_overfit_one_painted_object(toys):
    """First the autoencoder learns one object by heart, then the flow model."""
    torch.manual_seed(0)
    s, one = settings(sample__steps=20), toys[0]
    coder, painter = build("autoencoder", "materials", s), build("generator", "three_stage", s).paint
    train(coder, lambda: coder.loss(one), 250)
    with torch.no_grad():
        latent = coder.encode(one)
    mean, std = latent.tokens.mean((0, 1)), latent.tokens.std((0, 1))
    ready = latent.with_tokens((latent.tokens - mean) / std)
    many = ready[torch.zeros(16, dtype=torch.long)]
    train(painter, lambda: painter.loss(many), 200)
    made = painter.sample(ready, 0)
    with torch.no_grad():
        painted = coder.decode(made.with_tokens(made.tokens * std + mean))
    mesh, errors = marching_cubes(one.values[0]), []
    for light in ("noon", "studio"):
        a, b = (take_photo(mesh, lambda p, f=f: f.materials(p[None])[0], light, size=64)
                for f in (one, painted))  # fmt: skip
        errors.append(color_error(a, b))
    assert max(errors) < 8


def test_the_pipeline_keeps_the_paint(tmp_path):
    """All five models train one after another, and the samples still know their materials."""
    folder = RunFolder.create(settings(), tmp_path)
    pipeline = Pipeline(folder, say=lambda _: None)
    assert pipeline.run() is not None
    for stage in ("autoencoder", "structure_generator", "material_generator", "generator"):
        assert folder.finished(stage)
    shapes, _ = pipeline.sample(0, 2)
    paint = shapes.materials(torch.zeros(2, 4, 3))
    assert paint.shape == (2, 4, 5) and 0 <= paint.min() and paint.max() <= 1


def test_full_settings_fit_together():
    s = load(Path(__file__).resolve().parents[1] / "configs/full.toml")
    assert s.structure.grid * 8 == s.data.grid and s.autoencoder.name == "materials"


def test_the_camera_of_the_lesson_is_the_camera_of_the_photos():
    """The lesson finds the pixel of each point. `view_axes` must be a pure rotation for that."""
    axes = view_axes(35, 25)
    assert torch.allclose(axes @ axes.T, torch.eye(3), atol=1e-6)


def test_materials_of_a_data_pack(tmp_path):
    """Save the paint of a small pack, and read it again on the same bricks."""
    from add_bands import main as add_bands

    from flow3d.data.pack import prepare
    from flow3d.data.painted_pack import PaintedPack, save_paint

    prepare(ROOT / "data/samples", tmp_path, grid=32, views=0, pack=True)
    assert add_bands([str(tmp_path), "--grid", "32", "--workers", "2"]) == 0
    s = settings(data__source="painted_bands")
    s.data.pack = str(tmp_path)
    source = build("shape_source", "painted_bands", s)
    assert isinstance(source, PaintedPack)
    with pytest.raises(SettingsError, match="--materials"):
        source.items("train")
    from safetensors.torch import load_file

    wanted = {}
    for file in (tmp_path / "bands-32").glob("*.safetensors"):
        bricks = len(load_file(str(file))["cells"])
        wanted[file.stem] = torch.rand(bricks, 40)
        save_paint(tmp_path / "paint-32" / file.name, wanted[file.stem])
    shapes = source.items("train")
    names = [r["id"] for r in source.report["shapes"] if r["kept"] and r["split"] == "train"]
    whole = torch.cat([wanted[name] for name in names])
    assert torch.allclose(shapes.paint.values, whole, atol=0.01)
    assert build("autoencoder", "materials", s).loss(shapes[slice(0, 2)]).isfinite()
    save_paint(tmp_path / f"paint-32/{names[0]}.safetensors", torch.rand(3, 40))
    with pytest.raises(SettingsError, match="do not fit"):
        source.items("train")


def test_pictures_become_linear_paint():
    from add_bands import look_up

    picture = torch.zeros(64, 64, 3, dtype=torch.uint8).numpy()
    picture[:, 32:] = 188  # the right half: 0.5 as a linear number
    places = torch.tensor([[0.2, 0.5], [0.8, 0.5], [1.8, -0.5]], dtype=torch.float64)
    assert torch.allclose(look_up(picture, places, True)[:, 0], torch.tensor([0, 0.5, 0.5]), atol=0.01)
    assert look_up(picture, places, False)[1, 0] == pytest.approx(188 / 255, abs=1e-3)
    assert look_up((0.1, 0.2), places, False).shape == (3, 2)


def test_paint_of_an_original_file(tmp_path):
    """A red metal shape as a GLB file: every spot of its bricks must be red metal."""
    pytest.importorskip("point_cloud_utils")
    from add_bands import from_web, paint_from_web

    from flow3d.core.conventions import l_shape_mesh, write_mesh

    write_mesh(tmp_path / "plain.glb", l_shape_mesh())
    data = (tmp_path / "plain.glb").read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    facts = json.loads(data[20 : 20 + length])
    look = {"baseColorFactor": [0.6, 0.1, 0.1, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.3}
    facts["materials"] = [{"pbrMetallicRoughness": look}]
    facts["meshes"][0]["primitives"][0]["material"] = 0
    text = json.dumps(facts).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + data[20 + length :]
    (tmp_path / "red.glb").write_bytes(data[:8] + struct.pack("<I", 12 + len(body)) + body)

    address = str(tmp_path / "red.glb")
    band = from_web(address, 32)
    paint = paint_from_web(address, band.cells[:, 1:], 32).view(-1, 5)
    assert len(paint) == 8 * len(band)
    assert torch.allclose(paint, torch.tensor([0.6, 0.1, 0.1, 0.3, 1.0]).expand_as(paint))
