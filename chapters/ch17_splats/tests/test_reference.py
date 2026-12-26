"""Two splats by hand, a slow renderer that cannot be wrong, files that survive, one object by heart."""

import json
import math

import pytest
import torch

from flow3d.cli.main import main
from flow3d.cli.view import write_page
from flow3d.core.conventions import L_BOXES, linear_to_srgb, srgb_to_linear
from flow3d.core.device import seeded
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import build
from flow3d.geometry.lighting import AWAY, ZOOM
from flow3d.models.splats.decoder import LARGE, SMALL, SPLIT, SplatDecoder
from flow3d.models.splats.export_ply import COLUMNS, SHARE, read_splats, write_splats
from flow3d.models.splats.render import (
    Splats,
    flatten,
    numbers_for_viewer,
    render_on_gpu,
    render_splats,
    turn_matrix,
)
from flow3d.train.optim import Muon


def random_splats(count: int, seed: int = 0) -> Splats:
    """Splats of all sizes and directions."""
    random = seeded(seed)
    return Splats(
        torch.rand(count, 3, generator=random) - 0.5,
        torch.rand(count, 3, generator=random) * 0.08 + 0.005,
        torch.randn(count, 4, generator=random),
        torch.rand(count, generator=random),
        torch.rand(count, 3, generator=random),
    )


def settings(autoencoder: str = "materials", **train):
    """A tiny pipeline for grids with 32 cells per side."""
    return from_dict(
        {
            "run": {"name": "t", "size": "smoke", "seed": 0},
            "data": {"source": "painted_furniture", "grid": 32, "train_shapes": 6, "test_shapes": 4},
            "autoencoder": {"name": autoencoder, "latent_channels": 8, "width": 32},
            "structure": {"grid": 4, "latent_grid": 2, "width": 32, "layers": 2, "heads": 4},
            "generator": {
                "name": "three_stage" if autoencoder == "materials" else "two_stage",
                "width": 32, "layers": 2, "heads": 4,
            },
            "train": {"steps": 2, "batch_size": 3, "overfit_first": False} | train,
            "sample": {"steps": 3, "count": 2},
        }
    )  # fmt: skip


@pytest.fixture(scope="module")
def toys():
    """Four painted objects."""
    return build("shape_source", "painted_furniture", settings()).items("test")


# ---------------------------------------------------------------------------------- the renderer


def test_two_splats_by_hand():
    """The pixel from "Work it out on paper", in both orders."""
    red, blue = [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    for colors, opacity, wanted in (
        ((red, blue), (0.6, 0.5), (0.8, 0.2, 0.4)),
        ((blue, red), (0.5, 0.6), (0.5, 0.2, 0.7)),
    ):
        large = torch.full((2, 3), 0.3)  # so large that the middle pixel sees the full opacity
        front = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, -0.4]])  # the first one is in front
        turned = torch.tensor([[1.0, 0, 0, 0]] * 2)
        two = Splats(front, large, turned, torch.tensor(opacity), torch.tensor(colors))
        for splats in (two, two[torch.tensor([1, 0])]):  # the order in the list must not matter
            pixel = render_splats(splats, 0.0, 0.0, 65)[32, 32]
            on_paper = pixel[:3] + (1 - pixel[3])
            assert torch.allclose(on_paper, torch.tensor(wanted), atol=1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_same_picture_as_a_slow_renderer(seed):
    """Every pixel looks at every splat, one after another, from front to back."""
    splats, size = random_splats(40, seed), 40
    middle, spread, deep = flatten(splats, 100.0, -20.0, size)
    slow, left = torch.zeros(size, size, 4), torch.ones(size, size)
    y, x = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij")
    for i in deep.argsort().tolist():
        gap = torch.stack([x, y], dim=-1) - middle[i]
        far = ((gap @ spread[i].inverse()) * gap).sum(-1)
        share = left * splats.opacity[i] * torch.exp(-far / 2)
        slow += share[..., None] * torch.cat([linear_to_srgb(splats.color[i]), torch.ones(1)])
        left = left - share
    gap = (render_splats(splats, 100.0, -20.0, size) - slow).abs()
    assert gap.max() < 0.04 and gap.mean() < 0.002, "only the edge at three widths may differ"


@pytest.mark.gpu
def test_same_picture_as_gsplat():
    """The library that everybody uses, on an NVIDIA card."""
    pytest.importorskip("gsplat")
    splats = random_splats(300)
    there = Splats(*(getattr(splats, n).cuda() for n in splats.__annotations__))
    gap = (render_on_gpu(there, 35.0, 25.0, 128).cpu() - render_splats(splats, size=128)).abs()
    assert gap.max() < 0.05 and gap.mean() < 0.003


def test_the_middle_and_the_size_follow_the_camera():
    """A small ball in the center: its width in pixels follows from the distance."""
    ball = Splats(torch.zeros(1, 3), torch.full((1, 3), 0.05), torch.tensor([[1.0, 0, 0, 0]]),
                  torch.ones(1), torch.ones(1, 3))  # fmt: skip
    middle, spread, deep = flatten(ball, 70.0, -40.0, 100)
    assert torch.allclose(middle, torch.tensor([[50.0, 50.0]]), atol=1e-4)
    assert deep.item() == pytest.approx(AWAY)
    width = 0.05 * ZOOM * 100 / AWAY
    assert torch.allclose(spread[0], torch.eye(2) * (width**2 + 0.3), atol=1e-4)


def test_gradients_point_downhill():
    """A tiny step against the gradient must lower the loss by the predicted amount."""
    raw = random_splats(30)
    target = render_splats(random_splats(30, 9), size=32)
    for name in ("center", "scale", "rotation", "opacity", "color"):
        value = getattr(raw, name).clone().requires_grad_()
        parts = {n: getattr(raw, n) for n in raw.__annotations__} | {name: value}
        loss = ((render_splats(Splats(**parts), size=32) - target) ** 2).sum()
        (way,) = torch.autograd.grad(loss, value)
        step = 1e-3 / way.norm()
        parts[name] = (value - step * way).detach()
        after = ((render_splats(Splats(**parts), size=32) - target) ** 2).sum()
        assert (loss - after).item() == pytest.approx(1e-3 * way.norm().item(), rel=0.15), name


# ---------------------------------------------------------------------------------- the file


def l_shape_splats() -> Splats:
    """The "L" of chapter 02: 600 splats, each arm in its own color."""
    random, parts = seeded(0), []
    for low, high in torch.tensor(L_BOXES, dtype=torch.float32):
        parts.append(low + (high - low) * torch.rand(200, 3, generator=random))
    color = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.6, 0.1], [0.1, 0.1, 0.8]])
    base = random_splats(600)
    scale = torch.tensor([0.03, 0.01, 0.005]).expand(600, 3)
    return Splats(torch.cat(parts), scale, base.rotation, torch.full((600,), 0.9),
                  color.repeat_interleave(200, dim=0))  # fmt: skip


def test_colors_and_axes_survive_the_file(tmp_path):
    ours = l_shape_splats()
    path = write_splats(tmp_path / "deep" / "l.ply", ours)
    back = read_splats(path)
    for name in ("center", "scale", "opacity", "color"):
        assert torch.allclose(getattr(back, name), getattr(ours, name), atol=1e-4), name
    assert torch.allclose(turn_matrix(back.rotation), turn_matrix(ours.rotation), atol=1e-5)
    for turn, tilt in ((35, 25), (120, -50)):
        gap = render_splats(back, turn, tilt, 64) - render_splats(ours, turn, tilt, 64)
        assert gap.abs().max() < 1e-3


def test_the_file_has_the_usual_layout(tmp_path):
    """Read the columns without our reader, as another program does."""
    ours = l_shape_splats()
    head, _, body = write_splats(tmp_path / "l.ply", ours).read_bytes().partition(b"end_header\n")
    names = [line.split()[-1].decode() for line in head.splitlines() if b"property" in line]
    assert tuple(names) == COLUMNS and b"generated" in head
    table = torch.frombuffer(bytearray(body), dtype=torch.float32).view(600, len(names))
    column = {name: table[:, i] for i, name in enumerate(names)}
    up = column["y"].argmin()  # y points down in the file
    assert ours.center[up, 1] == ours.center[:, 1].max()
    assert torch.allclose(-column["z"], ours.center[:, 2])
    red = 0.5 + SHARE * column["f_dc_0"][0]
    assert srgb_to_linear(red).item() == pytest.approx(0.8, abs=1e-4)
    assert column["opacity"].sigmoid()[0].item() == pytest.approx(0.9, abs=1e-4)
    assert column["scale_0"].exp()[0].item() == pytest.approx(0.03, abs=1e-5)


def test_a_mesh_file_is_refused(tmp_path):
    path = tmp_path / "mesh.ply"
    path.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nend_header\n")
    with pytest.raises(ValueError, match="not a splat file"):
        read_splats(path)


def test_the_viewer_gets_the_same_blobs(tmp_path):
    """13 numbers for each splat, and a page that needs no other file."""
    ours = l_shape_splats()
    table = torch.frombuffer(bytearray(numbers_for_viewer(ours)), dtype=torch.float32).view(600, 13)
    assert torch.allclose(table[:, :3], ours.center)
    arms = turn_matrix(ours.rotation) * ours.scale[:, None]
    spread = arms @ arms.transpose(1, 2)
    assert torch.allclose(table[:, 3], spread[:, 0, 0], atol=1e-7)
    assert torch.allclose(table[:, 7], spread[:, 1, 2], atol=1e-7)
    page = write_page(write_splats(tmp_path / "l.ply", ours)).read_text(encoding="utf-8")
    assert "600 splats" in page and "webgl2" in page and "http" not in page.split("<script")[0]


# ---------------------------------------------------------------------------------- the decoder


def test_splats_stay_near_their_cells(toys):
    """Never outside the neighbor cells, never too small and never a needle."""
    s = settings()
    torch.manual_seed(0)
    coder, decoder = build("autoencoder", "materials", s), SplatDecoder(s)
    with torch.no_grad():
        made = decoder.net(coder.encode(toys), toys)
    cell = 1 / (SPLIT * 4)
    assert len(made) == len(toys)
    for i, splats in enumerate(made):
        assert len(splats) > 100
        assert (splats.scale >= SMALL * cell).all() and (splats.scale <= LARGE * cell).all()
        far = toys[i].distance(splats.center[None])[0].abs()
        assert far.max() < (0.87 + math.sqrt(3) * 1.5) * cell, "a splat left the surface"


def test_learn_one_object_by_heart(toys):
    """If this fails, longer training cannot help."""
    s = settings()
    torch.manual_seed(0)
    one = toys[0]
    coder, decoder = build("autoencoder", "materials", s), SplatDecoder(s)
    with torch.no_grad():
        latent = coder.encode(one)
    pictures = decoder.pictures(one)
    assert pictures.shape == (1, 12, 96, 96, 4) and pictures.dtype == torch.uint8
    optimizer, losses = Muon(decoder.parameters(), lr=1e-2), []
    for _ in range(80):
        loss = decoder.loss(latent, one, pictures)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert sum(losses[-10:]) < 0.4 * sum(losses[:10])


def test_shapes_without_materials_become_clay():
    s = settings("sparse")
    shapes = build("shape_source", "painted_furniture", s).items("test")
    from flow3d.core.stages import GridField

    plain = GridField(shapes.values[:1])
    pictures = SplatDecoder(s).pictures(plain).float() / 255
    seen = pictures[..., 3] > 0
    assert pictures[..., :3][seen].std(dim=0).max() < 0.2, "one material, only light and shade"


def test_needs_tokens_with_places():
    with pytest.raises(SettingsError, match="sparse"):
        SplatDecoder(from_dict({"run": {"name": "t", "size": "smoke", "seed": 0}}))


# ---------------------------------------------------------------------------------- the pipeline


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A finished run with painted shapes and without splats."""
    folder = RunFolder.create(settings(), tmp_path_factory.mktemp("runs"))
    Pipeline(folder, "cpu", say=lambda _: None).run()
    return folder.path


def test_add_splats_to_a_finished_run(finished, tmp_path, capsys):
    before = {n: (finished / n).read_bytes() for n in ("settings.toml", "report.json")}
    export = ["export", "--run", str(finished), "--format", "ply", "--count", "2"]
    export += ["--out", str(tmp_path)]
    assert main(export) == 2
    assert "flow3d train splats --resume" in capsys.readouterr().err
    assert main(["train", "splats", "--resume", str(finished), "--yes"]) == 0
    assert {n: (finished / n).read_bytes() for n in before} == before, "the run itself must stay"
    state = json.loads((finished / "state.json").read_text(encoding="utf-8"))
    assert state["state"] == "done" and "splats" in state["finished_stages"]
    assert main(["train", "splats", "--resume", str(finished), "--yes"]) == 0
    assert "already trained" in capsys.readouterr().out
    if main(export) == 0:  # two steps of training may leave every shape empty
        files = sorted(tmp_path.glob("*.ply"))
        assert files and len(read_splats(files[0])) > 0
    # The settings of a finished run are fixed.
    assert main(["train", "splats", "--resume", str(finished), "optim.lr=1"]) == 2


def test_the_pipeline_stops_after_the_splats(tmp_path):
    s = settings(stage="splats")
    s.decoder.name = "splats"
    folder = RunFolder.create(s, tmp_path)
    pipeline = Pipeline(folder, "cpu", say=lambda _: None)
    assert pipeline.estimate().minutes > 0
    assert pipeline.run() is None and folder.state == "stopped"
    assert folder.finished("splats") and not folder.finished("generator")
    shape = pipeline.rebuild(pipeline.items("test")[0])
    path = pipeline.decoder.export(shape, tmp_path / "one.ply")
    assert len(read_splats(path)) == pipeline.decoder.facts["splats"]
    # The same latent also becomes a mesh.
    build("decoder", "clean_mesh", s).export(shape, tmp_path / "one.glb")
    assert (tmp_path / "one.glb").stat().st_size > 1000
