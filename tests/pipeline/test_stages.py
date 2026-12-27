"""Checks that every version of every stage must pass.

Each registered stage is tested automatically, so a chapter that adds one adds no test here.
"""

import json

import pytest
import torch

from flow3d.core import stages
from flow3d.core.conventions import cell_centers, l_shape_distance, read_mesh
from flow3d.core.metrics import mesh_is_closed, overlap
from flow3d.core.runs import RunFolder
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, Latent
from flow3d.data.clean import weld

STAGED = {"two_stage": "sparse", "three_stage": "materials"}  # generators for sparse tokens


def settings(**names):
    """Tiny settings. Parts that need more than a name get it here."""
    sections = {
        "run": {"seed": 1, "name": "check"},
        "data": {"grid": 32, "train_shapes": 24, "test_shapes": 8},
        "generator": {"width": 48, "layers": 2, "heads": 4},
        "train": {"steps": 3, "batch_size": 8, "overfit_first": False},
        "sample": {"steps": 4, "count": 3},
    }
    for kind, name in names.items():
        sections.setdefault(kind, {})["name"] = name
    if names.get("generator") == "photo_flow":
        sections["condition"] = {"image_encoder": "scratch:tiny"}
    if names.get("generator") == "few_step":  # its loss works before a teacher is opened
        sections["distill"] = {"from_run": "a finished run"}
    if names.get("generator") == "lora_flow":  # the test adds a finished run
        sections["finetune"] = {"from_run": "a finished run", "rank": 2}
    if names.get("generator") in STAGED:
        sections["autoencoder"] = {"name": STAGED[names["generator"]], "width": 32}
        sections["structure"] = {"grid": 4, "latent_grid": 2, "width": 48, "layers": 2, "heads": 4}
    return from_dict(sections)


def each(kind):
    return pytest.mark.parametrize("name", stages.names(kind))


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.values(), b.values(), strict=True))


# ---------------------------------------------------------------------------------- shapes


@each("shape_source")
def test_shape_source(name):
    if name not in ("formula", "toy_furniture", "painted_furniture"):
        pytest.skip("needs files: tested with its own chapter")
    source, again = (stages.build("shape_source", name, settings()) for _ in range(2))
    train, test = source.items("train"), source.items("test")
    assert (len(train), len(test)) == (24, 8) and train.grid_size == 32
    assert torch.equal(train.values, again.items("train").values), "same seed, same shapes"
    assert not torch.equal(train.values[:8], test.values), "test shapes must be new"
    solid = train.values < 0
    assert solid.flatten(1).any(1).all(), "no shape is empty"
    assert (train.values[:, 0, 0, 0] > 0).all(), "the corner of the cube is outside"
    # Neighboring cells are 1/32 apart, so a true distance cannot change by more than that.
    assert train.values.diff(dim=1).abs().max() <= 1 / 32 + 1e-5
    # The longest side is 1, so solid cells reach the first or last layer of some axis.
    reach = [(solid.movedim(axis, 1)[:, 0].flatten(1).any(1)) for axis in (1, 2, 3)]
    assert torch.stack(reach).any(0).all()
    assert source.card != "unknown"


# ---------------------------------------------------------------------------------- autoencoder


@each("autoencoder")
def test_autoencoder(name):
    if name == "triposg":
        pytest.skip("needs 1 GB of weights: tested with a tiny copy in chapter 21")
    torch.manual_seed(0)
    s = settings(autoencoder=name)
    coder = stages.build("autoencoder", name, s).eval()
    source = "painted_furniture" if name == "materials" else "formula"
    shapes = stages.build("shape_source", source, s).items("test")
    with torch.no_grad():
        latent = coder.encode(shapes)
        rebuilt = coder.decode(latent)
    assert isinstance(latent, Latent) and len(latent) == len(shapes)
    channels = s.autoencoder.latent_channels
    if name in STAGED.values():  # one token for each used block, and a mask for the filling
        wide = channels * (2 if name == "materials" else 1)
        assert latent.tokens.shape == (*latent.mask.shape, wide)
        assert latent.coords.shape == (*latent.mask.shape, 3) and latent.mask.any(1).all()
    else:
        assert latent.tokens.shape[1:] == (s.autoencoder.latent_tokens, channels)
    assert latent.tokens.isfinite().all()
    assert rebuilt.values.shape == shapes.values.shape
    with torch.no_grad():
        assert torch.equal(coder.encode(shapes).tokens, latent.tokens), "encoding is repeatable"
    if coder.trainable:
        coder.loss(shapes).backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in coder.parameters())
    else:
        assert overlap(rebuilt.values, shapes.values).mean() > 0.85


def test_simple_autoencoder_keeps_axes_in_order():
    grid = l_shape_distance(cell_centers(32))[None]
    coder = stages.build("autoencoder", "simple", settings())
    rebuilt = coder.decode(coder.encode(GridField(grid))).values
    assert overlap(rebuilt, grid).item() > 0.8
    for turned in (grid.transpose(1, 2), grid.transpose(1, 3), grid.flip(1), grid.flip(2)):
        assert overlap(rebuilt, turned).item() < 0.7


# ---------------------------------------------------------------------------------- generator


def small_base(folder):
    """A finished run that a fine-tuning can start from."""
    from flow3d.core.pipeline import Pipeline

    run = RunFolder.create(settings(generator="vecset_flow"), folder / "base")
    Pipeline(run, "cpu", say=lambda _: None).run()
    return run.path


@each("generator")
def test_generator(name, tmp_path):
    s = settings(generator=name)
    a = s.autoencoder
    if name == "lora_flow":
        s.finetune.from_run = str(small_base(tmp_path))
    torch.manual_seed(0)
    maker = stages.build("generator", name, s)
    if name in STAGED:
        shapes = stages.build("shape_source", "painted_furniture", s).items("test")
        with torch.no_grad():
            latent = stages.build("autoencoder", a.name, s).encode(shapes)
    else:
        latent = Latent(torch.randn(4, a.latent_tokens, a.latent_channels))
    loss = maker.loss(latent)
    assert loss.ndim == 0 and loss.isfinite()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in maker.parameters())

    with torch.no_grad():  # a new model starts with zeros at the end, so give it some opinions
        for p in maker.parameters():
            p += 0.02 * torch.randn_like(p)
    first = maker.sample(None, seed=5, count=2).tokens
    assert len(first) == 2 and first.shape[-1] == latent.tokens.shape[-1]
    assert name in STAGED or first.shape[1] == a.latent_tokens
    torch.randn(3)  # other random numbers in between must not matter
    assert torch.equal(first, maker.sample(None, seed=5, count=2).tokens)
    assert not torch.equal(first, maker.sample(None, seed=6, count=2).tokens)

    run = RunFolder.create(s, tmp_path)
    run.save("generator", 1, maker.state_dict(), "formula-shapes")
    torch.manual_seed(99)
    other = stages.build("generator", name, s)
    assert not same_weights(other.state_dict(), maker.state_dict())
    other.load_state_dict(run.load("generator")[0])
    assert torch.equal(first, other.sample(None, seed=5, count=2).tokens)


# ---------------------------------------------------------------------------------- decoder


@each("decoder")
def test_decoder(name, tmp_path):
    if stages.find("decoder", name).trainable:
        pytest.skip("needs a latent and training: tested with its own chapter")
    decoder = stages.build("decoder", name, settings())
    field = GridField(l_shape_distance(cell_centers(48))[None])
    path = decoder.export(field, tmp_path / "l.glb")
    # A file with a texture stores a corner twice where two texture islands meet. Join them first.
    mesh = weld(read_mesh(path), [])
    # The L shape is 0.6 wide, 1.0 tall and 0.4 deep, and its foot points to +X.
    size = torch.tensor(mesh.vertices.max(0) - mesh.vertices.min(0))
    assert torch.allclose(size, torch.tensor([0.6, 1.0, 0.4], dtype=size.dtype), atol=0.03)
    assert mesh_is_closed(mesh)
    from flow3d.core.conventions import signed_volume

    assert signed_volume(mesh) > 0, "faces must look outward"
    with pytest.raises(ValueError, match="empty"):
        decoder.export(GridField(torch.ones(1, 8, 8, 8)), tmp_path / "none.glb")


# ---------------------------------------------------------------------------------- all together


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    from flow3d.core.pipeline import Pipeline

    folder = RunFolder.create(settings(), tmp_path_factory.mktemp("runs"))
    report = Pipeline(folder, "cpu", say=lambda _: None).run()
    return folder.path, report


@each("reporter")
def test_reporter(name, finished_run):
    path, report = finished_run
    assert json.loads((path / "report.json").read_text(encoding="utf-8")) == report
    assert all((path / image).stat().st_size > 1000 for image in report["images"])
    assert RunFolder(path).state == "done"


def test_opened_run_makes_the_same_shapes_again(finished_run):
    from flow3d.core.pipeline import open_run

    (a, _), (b, _) = (open_run(finished_run[0], "cpu").sample(4, 2) for _ in range(2))
    assert torch.equal(a.values, b.values)


def test_whole_pipeline_is_repeatable(finished_run, tmp_path):
    from flow3d.core.pipeline import Pipeline

    folder = RunFolder.create(settings(), tmp_path)
    Pipeline(folder, "cpu", say=lambda _: None).run()
    old, _ = RunFolder(finished_run[0]).load("generator")
    new, _ = folder.load("generator")
    assert same_weights(old, new)


def test_a_run_can_take_the_autoencoder_of_another_run(tmp_path):
    from dataclasses import replace

    from flow3d.core.pipeline import Pipeline, open_run
    from flow3d.core.settings import SettingsError

    s = settings(autoencoder="dense", generator="dense_flow")
    s.autoencoder.latent_channels = 8
    first = RunFolder.create(s, tmp_path)
    Pipeline(first, "cpu", say=lambda _: None).run()
    again = replace(s, autoencoder=replace(s.autoencoder, from_run=str(first.path)))
    second = RunFolder.create(replace(again, run=replace(s.run, name="second")), tmp_path)
    Pipeline(second, "cpu", say=lambda _: None).run()
    a, b = (open_run(run.path, "cpu").autoencoder.state_dict() for run in (first, second))
    assert same_weights(a, b)
    assert second.read_log("autoencoder") == [], "nothing was trained"

    other = replace(again, autoencoder=replace(again.autoencoder, latent_channels=16))
    third = RunFolder.create(replace(other, run=replace(s.run, name="third")), tmp_path)
    with pytest.raises(SettingsError, match="must be the same"):
        Pipeline(third, "cpu", say=lambda _: None).run()
