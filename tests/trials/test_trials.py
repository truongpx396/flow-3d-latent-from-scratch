"""The trial code of Phase 5, tested on shapes with known answers. Nothing is downloaded.

The trial spends real money, so its parts are compared with simple versions first.
"""

import json

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

pytest.importorskip("scipy")

from dev.trials import autoencoders, common, data, flows  # noqa: E402
from flow3d.core.conventions import cell_centers, l_shape_distance, l_shape_mesh  # noqa: E402
from flow3d.core.metrics import overlap, pieces  # noqa: E402

# ------------------------------------------------------------------ the list of objects


def test_color_variants_share_a_split_and_come_last():
    size = {"extent_x": "1.0001", "extent_y": "0.5", "extent_z": "0.5"}
    models = {f"a{i}": size | {"path": f"a{i}.glb"} for i in range(3)}
    models |= {f"b{i}": size | {"path": f"b{i}.glb", "extent_y": f"0.{i + 100}"} for i in range(60)}
    models["rug"] = size | {"path": "rug.glb"}
    listings = [
        {"3dmodel_id": name, "product_type": [{"value": "RUG" if name == "rug" else "CHAIR"}]}
        for name in models
    ]
    rows = data.arrange(models, [*listings, {"3dmodel_id": "missing"}])
    assert {r.id for r in rows} == set(models) - {"rug"}
    same = [r for r in rows if r.id.startswith("a")]
    assert len({(r.twin, r.split) for r in same}) == 1
    assert len({r.twin for r in rows[:61]}) == 61  # every shape once, before the first repeat
    assert {r.split for r in rows} == {"train", "test"}
    assert [len(data.choose(rows, n)) for n in (5, None)] == [5, 63]


# ------------------------------------------------------------------ files


def glb(tmp_path, node_turn=None):
    """An "L" with a picture, written by a trusted library."""
    mesh = l_shape_mesh()
    picture = Image.new("RGB", (4, 4), (200, 30, 30))
    look = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=picture),
    )
    scene = trimesh.Scene()
    solid = trimesh.Trimesh(mesh.vertices * 3 + 1, mesh.faces, visual=look, process=False)
    scene.add_geometry(solid, transform=node_turn)
    path = tmp_path / "l.glb"
    scene.export(path)
    return path


def test_reading_a_file_matches_a_trusted_reader(tmp_path):
    turn = trimesh.transformations.rotation_matrix(0.7, [0, 1, 0.3], [1, 2, 3])
    path = glb(tmp_path, turn)
    (part,) = data.read_parts(str(path))
    trusted = trimesh.load_scene(path).to_mesh()
    low, high = trusted.bounds
    wanted = (trusted.vertices - (low + high) / 2) / (high - low).max()
    ours = part.vertices[part.faces].mean(1)
    theirs = np.asarray(wanted)[trusted.faces].mean(1)
    assert np.abs(ours[np.lexsort(ours.T)] - theirs[np.lexsort(theirs.T)]).max() < 1e-5
    assert part.paint.shape == (4, 4, 3) and tuple(part.paint[0, 0]) == (200, 30, 30)
    assert isinstance(data.read_parts(str(path), painted=False)[0].paint, tuple)


# ------------------------------------------------------------------ distance bands


def l_band(n):
    """The exact band of the "L", in the same form as the trial data."""
    grid = l_shape_distance(cell_centers(n)).numpy() * n
    blocks = data.to_blocks(grid)
    active = (np.abs(blocks) <= 1).any(-1)
    values = (blocks[active] / data.BAND).clip(-1, 1)
    return torch.from_numpy(np.argwhere(active)), torch.from_numpy(values).float()


def test_blocks_and_back():
    grid = np.random.default_rng(0).random((16, 16, 16))
    blocks = data.to_blocks(grid)
    assert np.array_equal(blocks[1, 0, 1], grid[8:, :8, 8:].ravel())
    assert np.array_equal(data.from_blocks(blocks), grid)


def test_a_band_holds_the_whole_shape_with_the_right_axes():
    n, exact = 128, l_shape_distance(cell_centers(128))
    grid = data.band_to_grid(*l_band(n), n // 8)
    assert torch.equal(grid < 0, exact < 0)  # also deep inside, where nothing is stored
    near = exact.abs() < 2 / n
    assert (grid - exact)[near].abs().max() < 1e-5


@pytest.mark.parametrize("n", [64, 128])
def test_distances_from_triangles_match_the_formula(n):
    pytest.importorskip("point_cloud_utils")
    mesh = l_shape_mesh()
    cells, values = data.distance_band(mesh.vertices, mesh.faces, n)
    grid = data.band_to_grid(cells, values.float() / 127, n // 8)
    exact = l_shape_distance(cell_centers(n)) - data.SKIN / n  # the solid is a little thicker
    assert overlap(grid[None], exact[None]).item() > 0.99
    stored = torch.from_numpy(data.to_blocks(exact.numpy()))[tuple(cells.long().T)] * n / data.BAND
    near = (stored > 0) & (stored < 0.5)  # outside, up to two fine cells away
    assert near.sum() > 1000
    assert (values.float() / 127 - stored)[near].abs().max() < 0.01


def test_open_sheets_and_hidden_parts_become_one_solid():
    pytest.importorskip("point_cloud_utils")
    corners = np.array([[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5]])
    sheet = np.array([[0, 1, 2], [0, 2, 3]])
    grid = data.band_to_grid(*_unit(data.distance_band(corners, sheet, 64)), 8)
    solid = (grid < 0).nonzero()[:, 1]
    assert solid.unique().tolist() == [31, 32]  # a thin plate in the middle layers
    outer = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    hidden = trimesh.creation.icosphere(subdivisions=3, radius=0.25)
    both = trimesh.util.concatenate([outer, hidden])
    alone = data.distance_band(outer.vertices, outer.faces, 64)
    together = data.distance_band(both.vertices, both.faces, 64)
    assert torch.equal(alone[0], together[0])  # the inner ball adds no tokens
    ball = data.band_to_grid(*_unit(together), 8)
    assert pieces(ball) == 1 and ball[32, 32, 32] < 0


def _unit(band):
    return band[0], band[1].float() / 127


# ------------------------------------------------------------------ models


def test_mixing_neighbors_equals_a_dense_convolution():
    # Constitution V: a sparse operation must match its dense form.
    m, width = 6, 5
    full = torch.rand(2, m, m, m, generator=torch.Generator().manual_seed(1)) < 0.4
    owner, *place = full.nonzero(as_tuple=True)
    cells = torch.stack(place, -1)
    mixed = torch.randperm(len(cells))  # the order of the cells must not matter
    cells, owner = cells[mixed], owner[mixed]
    block = autoencoders.Mix(width).double()
    x = torch.randn(len(cells), width, dtype=torch.float64)
    sparse = block.mix(x, autoencoders.neighbors(cells, owner, m))
    kernel = torch.zeros(width, 1, 3, 3, 3, dtype=torch.float64)
    steps = [(1, 1, 1), (2, 1, 1), (0, 1, 1), (1, 2, 1), (1, 0, 1), (1, 1, 2), (1, 1, 0)]
    for row, step in enumerate(steps):
        kernel[(slice(None), 0, *step)] = block.share[row]
    dense = torch.zeros(2, width, m, m, m, dtype=torch.float64)
    where = (owner, slice(None), *cells.T)
    dense[where] = x
    wanted = torch.nn.functional.conv3d(dense, kernel, padding=1, groups=width)[where]
    assert torch.allclose(sparse, wanted)


def test_structure_patches_keep_their_places():
    for m in (32, 16):  # the second is the fallback with less detail
        model = autoencoders.StructureAutoencoder(m, width=64, layers=1)
        full = torch.rand(2, m, m, m) < 0.3
        # Without any layers, cutting and joining must give the input back.
        model.encoder = model.decoder = torch.nn.Identity()
        model.place = torch.zeros(1)
        size = model.patch**3
        model.enter = model.open = model.leave = torch.nn.Identity()
        model.squeeze = _Twice()
        codes, _ = model.encode(full)
        assert codes.shape == (2, 512, size)
        assert torch.equal(model.decode(codes) > 0, full)


class _Twice(torch.nn.Module):
    def forward(self, x):
        return torch.cat([x, x], -1)


def small_flow():
    """A flow model whose output is not zero, as it would be right after creation."""
    torch.manual_seed(0)
    model = flows.FlowModel(128, 2).eval()
    for weight in model.parameters():
        torch.nn.init.normal_(weight, std=0.2)
    return model


def test_filled_up_tokens_change_nothing():
    model = small_flow()
    rows = [torch.randn(k, flows.CHANNELS) for k in (5, 9)]
    cells = [torch.randint(0, 32, (k, 3)) for k in (5, 9)]
    photo, t = torch.randn(2, 7, flows.IMAGE_WIDTH), torch.tensor([0.3, 0.6])
    x, mask = flows.pad(rows)
    together = model(x, t, flows.pad(cells)[0], mask, photo)
    for i, k in enumerate((5, 9)):
        alone = model(rows[i][None], t[i : i + 1], cells[i][None], None, photo[i : i + 1])
        assert torch.allclose(together[i, :k], alone[0], atol=1e-5)
    y = x.clone()
    y[0, 5:] = 100.0
    assert torch.allclose(model(y, t, flows.pad(cells)[0], mask, photo)[0, :5], together[0, :5])


def test_attention_sees_steps_between_cells_not_their_order():
    model = small_flow()
    x, cells = torch.randn(1, 6, flows.CHANNELS), torch.randint(0, 20, (1, 6, 3))
    photo, t = torch.randn(1, 7, flows.IMAGE_WIDTH), torch.tensor([0.5])
    out = model(x, t, cells, None, photo)
    order = torch.randperm(6)
    assert torch.allclose(
        model(x[:, order], t, cells[:, order], None, photo), out[:, order], atol=1e-5
    )
    assert torch.allclose(model(x, t, cells + 3, None, photo), out, atol=1e-5)
    assert not torch.allclose(model(x, t, cells.flip(-1), None, photo), out, atol=1e-3)


def test_colors_land_in_the_right_place():
    pytest.importorskip("mitsuba")
    # A square that faces the camera. In glTF, the place (0, 0) is the top left of the picture.
    corners = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]])
    faces = np.array([[0, 3, 2], [0, 2, 1]])
    places = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    paint = np.zeros((64, 64, 3), dtype=np.uint8)
    paint[:32, :32] = (255, 0, 0)  # top left is red
    paint[32:, 32:] = (0, 0, 255)  # bottom right is blue
    part = data.Part(corners, faces, places, paint)
    view = data.photograph([part], [(0.0, 0.0)], size=64)["views"][0].int()
    assert view[22, 22, 0] > 100 > view[22, 22, 2]
    assert view[42, 42, 2] > 100 > view[42, 42, 0]
    assert view[22, 42, :3].max() < 60 and view[42, 22, :3].max() < 60


def test_no_part_of_an_object_is_cut_off():
    pytest.importorskip("mitsuba")
    cube = trimesh.creation.box((1, 1, 1))
    part = data.Part(cube.vertices, cube.faces, None, (0.5, 0.5, 0.5))
    angles = [data.FIRST_CAMERA, (45.0, 40.0), (-75.0, 5.0)]
    mask = data.photograph([part], angles, size=64)["views"][..., 3]
    for edge in (mask[:, 0], mask[:, -1], mask[:, :, 0], mask[:, :, -1]):
        assert edge.max() < 26  # below 10%: only the soft edge of a pixel nearby


def test_the_generated_shape_is_drawn_from_the_camera_of_the_photo():
    pytest.importorskip("mitsuba")
    mesh = l_shape_mesh()
    part = data.Part(mesh.vertices, mesh.faces, None, (0.5, 0.5, 0.5))
    photo = data.photograph([part], [data.FIRST_CAMERA], size=320)["views"][0, ..., 3] > 127
    drawn = np.asarray(flows.picture_of(l_shape_distance(cell_centers(128)), 320))
    shape = torch.from_numpy((drawn != 255).any(-1))
    assert (photo & shape).sum() / (photo | shape).sum() > 0.97
    assert (np.asarray(flows.picture_of(None)) == 255).all()


def test_a_hidden_photo_is_really_hidden():
    model = small_flow()
    x, cells = torch.randn(2, 6, flows.CHANNELS), torch.randint(0, 20, (2, 6, 3))
    t, hide = torch.tensor([0.5, 0.5]), torch.tensor([True, False])
    a, b = (model(x, t, cells, None, torch.randn(2, 7, flows.IMAGE_WIDTH), hide) for _ in range(2))
    assert torch.equal(a[0], b[0]) and not torch.allclose(a[1], b[1])


def test_training_works_with_the_small_numbers_of_a_graphics_card():
    # No free test machine has a card, but the processor knows the same 16-bit numbers.
    cells, values = l_band(128)
    objects = [(cells.byte(), (values * 127).round().to(torch.int8))] * 2
    listed, near, _, _ = autoencoders.one_list(objects, 16, "cpu")
    rows = [
        (torch.randn(k, flows.CHANNELS), torch.randint(0, 32, (k, 3)), torch.randn(2, 7, 384))
        for k in (5, 9)
    ]
    batch = flows.Latents.collate(rows, "cpu")
    rough, fine, flow = _small_model("structure", 128), _small_model("shape", 128), small_flow()
    with torch.autocast("cpu", torch.bfloat16):
        losses = [
            rough.loss(autoencoders.full_cells([cells, cells], 16, "cpu")),
            fine.loss(listed, near),
            flows.flow_loss(flow, batch),
        ]
        made = flows.generate(flow, *batch[1:], seed=0, steps=2)
    for loss, model in zip(losses, (rough, fine, flow), strict=True):
        assert loss.dtype == torch.float32 and loss.isfinite()
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert made.dtype == torch.float32 and made.isfinite().all()


def test_the_trial_models_have_the_planned_size():
    with torch.device("meta"):
        model = flows.FlowModel(*flows.SIZES["trial"])
    assert 55e6 < sum(p.numel() for p in model.parameters()) < 65e6


# ------------------------------------------------------------------ the whole chain


def prepared(folder, count=12):
    """Prepared objects as the data script writes them: "L" shapes with random pictures."""
    cells, values = l_band(128)
    band = (values * 127).round().to(torch.int8)
    (folder / "shapes").mkdir(parents=True)
    lines = ["id,path,group,twin,split"]
    for i in range(count):
        tensors = {"cells_128": cells.to(torch.uint8).contiguous(), "band_128": band}
        tensors["views"] = torch.randint(0, 255, (2, 224, 224, 4), dtype=torch.uint8)
        data.save_file(tensors, str(data.shape_file(folder, f"o{i}")))
        lines.append(f"o{i},none,chair,shape{i},{'test' if i % 2 else 'train'}")
    (folder / "objects.csv").write_text("\n".join(lines) + "\n")


def test_every_stage_runs_in_order_and_refuses_a_missed_target(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    prepared(tmp_path / "data")
    monkeypatch.setitem(flows.SIZES, "trial", (64, 1))
    monkeypatch.setattr(flows, "load_encoder", lambda folder, device: _Encoder())
    monkeypatch.setattr(autoencoders, "make_model", _small_model)
    monkeypatch.setattr(flows, "can_learn", lambda *_: True)  # it needs minutes, not seconds
    monkeypatch.setattr(common, "seconds_each", lambda *_: 0.95)  # so one hour means 3600 steps
    same = ["--data", "data", "--detail", "128", "--device", "cpu"]

    def call(module, *words):
        monkeypatch.setattr("sys.argv", ["trial", *words, *same])
        return module.main()

    short = ["--hours", str(3.5 / 3600)]  # three steps
    assert call(autoencoders, "structure", *short, "--batch", "2") == 1  # far from its target
    with pytest.raises(SystemExit, match="has not met its target"):
        call(flows, "save")
    call(autoencoders, "shape", *short, "--batch", "2")
    for stage in ("structure", "shape"):  # pretend, to test the rest of the chain
        path = tmp_path / f"runs/trial-{stage}-autoencoder/scores.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"passed": True}))
    assert call(flows, "save") == 0
    scale = data.load_file("data/latents-trial/scale.st")
    assert set(scale) == {"rough_mean", "rough_spread", "fine_mean", "fine_spread"}
    for stage in ("structure", "detail"):
        assert call(flows, stage, *short, "--tokens", "1024") == 0
    assert call(flows, "sample", "--count", "2") == 0
    assert (tmp_path / "runs/trial-human-test/page/index.html").exists()
    assert "TARGET MISSED" in capsys.readouterr().out


class _Encoder(torch.nn.Module):
    def forward(self, pictures):
        return torch.zeros(len(pictures), 7, flows.IMAGE_WIDTH)


def _small_model(stage, detail):
    if stage == "structure":
        return autoencoders.StructureAutoencoder(detail // 8, width=64, layers=1)
    return autoencoders.ShapeAutoencoder(width=32, layers=1)
