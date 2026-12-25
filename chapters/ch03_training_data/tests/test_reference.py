"""Hand-worked areas, repairs with a known answer, and splits without leaks."""

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from flow3d.core.conventions import (
    Mesh,
    boxes_mesh,
    cell_centers,
    l_shape_distance,
    l_shape_mesh,
    read_mesh,
    signed_volume,
)
from flow3d.core.metrics import mesh_is_closed, overlap_matrix
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import build
from flow3d.data.clean import clean, distance_grid
from flow3d.data.credits import card_problems, license_problem, read_card
from flow3d.data.pack import complete, prepare
from flow3d.data.render_views import render_views
from flow3d.data.sample import areas, describe, narrow_band, query_points, sharp_edges
from flow3d.data.split import groups, split

ROOT = Path(__file__).resolve().parents[3]
SAMPLES = ROOT / "data" / "samples"
CUSTOM = {"seed": 0, "size": "custom"}


def test_hand_worked_areas():
    """A triangle with legs 3 and 4 has the area 6; one with legs 1 and 2 has 1."""
    vertices = np.array([[0.0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 0, 0], [0, 0, 2]])
    mesh = Mesh(vertices, np.array([[0, 1, 2], [0, 3, 4]]))
    assert np.allclose(areas(mesh), [6, 1])


def test_known_damage_is_repaired_exactly():
    whole = l_shape_mesh()
    faces = whole.faces[1:].copy()  # one hole
    faces[3] = faces[3][::-1]  # one turned face
    faces = np.concatenate([faces, faces[:2]])  # two repeated faces
    loose = Mesh(whole.vertices[faces].reshape(-1, 3) * 30, np.arange(3 * len(faces)).reshape(-1, 3))
    result = clean(loose)
    assert result.reason == "" and mesh_is_closed(result.mesh)
    assert signed_volume(result.mesh) == pytest.approx(signed_volume(whole), rel=1e-6)
    text = " ".join(result.repairs)
    for word in ("joined", "repeated", "turned", "closed 1 hole"):
        assert word in text


def test_inside_out_mesh_is_turned():
    result = clean(l_shape_mesh().flipped())
    assert signed_volume(result.mesh) > 0 and "turned" in " ".join(result.repairs)


def test_a_clean_mesh_is_left_alone():
    result = clean(l_shape_mesh())
    assert result.repairs == [] and len(result.mesh.faces) == len(l_shape_mesh().faces)


def test_overlapping_parts_become_one_surface():
    a = boxes_mesh(np.array([[[-0.5, -0.5, -0.5], [0.2, 0.1, 0.1]]]))
    b = boxes_mesh(np.array([[[-0.2, -0.2, -0.2], [0.5, 0.5, 0.5]]]))
    both = Mesh(np.concatenate([a.vertices, b.vertices]), np.concatenate([a.faces, b.faces + 8]))
    result = clean(both)
    exact = 0.7 * 0.6 * 0.6 + 0.7**3 - 0.4 * 0.3 * 0.3
    assert mesh_is_closed(result.mesh)
    assert signed_volume(result.mesh) == pytest.approx(exact, rel=0.03)


@pytest.mark.parametrize(
    ("name", "word"), [("loose_triangles", "inside"), ("chair_and_lamp", "separate")]
)
def test_hopeless_files_are_rejected_with_a_reason(name, word):
    result = clean(read_mesh(SAMPLES / f"{name}.glb"))
    assert result.mesh is None and word in result.reason


def test_empty_and_open_meshes_are_rejected():
    empty = clean(Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    assert "no triangles" in empty.reason
    box = boxes_mesh(np.array([[[-0.5] * 3, [0.5] * 3]]))
    assert "open" in clean(Mesh(box.vertices, box.faces[4:])).reason


def test_the_broken_chair_becomes_the_chair():
    broken = clean(read_mesh(SAMPLES / "broken_chair.glb"))
    whole = clean(read_mesh(SAMPLES / "chair.glb"))
    assert broken.reason == "" and mesh_is_closed(broken.mesh)
    a, b = distance_grid(broken.mesh, 32), distance_grid(whole.mesh, 32)
    assert overlap_matrix(a[None], b[None]).item() > 0.99


def test_fast_grid_agrees_with_the_slow_one():
    from flow3d.geometry.voxels import mesh_to_grid

    fast, slow = distance_grid(l_shape_mesh(), 32), mesh_to_grid(l_shape_mesh(), 32)
    assert torch.equal(fast < 0, slow < 0)
    near = slow.abs() < 2 / 32
    assert torch.allclose(fast[near], slow[near], atol=1e-6)


def test_samples_lie_on_the_surface():
    shape = describe(l_shape_mesh(), seed=0, band=32)
    assert l_shape_distance(shape["surface_points"]).abs().max() < 1e-6
    assert torch.allclose(shape["surface_normals"].norm(dim=-1), torch.ones(4096), atol=1e-5)
    assert l_shape_distance(shape["sharp_points"]).abs().max() < 1e-6
    out = shape["query_distance"] > 0
    exact = l_shape_distance(shape["query_points"])
    assert torch.equal(exact > 0, out)
    assert torch.allclose(exact[out], shape["query_distance"][out], atol=1e-5)


def test_sharp_edges_of_a_box():
    box = boxes_mesh(np.array([[[-0.5] * 3, [0.5] * 3]]))
    edges = sharp_edges(box)
    assert len(edges) == 12, "the six flat diagonals are not sharp"
    assert np.allclose(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=-1), 1)


def test_query_points_are_mostly_near():
    _, distance = query_points(l_shape_mesh(), 4000, torch.Generator().manual_seed(0))
    assert 0.4 < (distance.abs() < 0.02).float().mean() < 0.8


def test_narrow_band_holds_the_surface():
    cells, corners = narrow_band(l_shape_mesh(), 32)
    assert cells.shape[1] == 3 and corners.shape == (len(cells), 8) and len(cells) < 32**3 / 4
    grid = l_shape_distance(cell_centers(33) * 33 / 32)  # 33 corners along each side
    low = -torch.nn.functional.max_pool3d(-grid[None, None], 2, 1)[0, 0]
    high = torch.nn.functional.max_pool3d(grid[None, None], 2, 1)[0, 0]
    crossed = torch.nonzero((low < -1e-6) & (high > 1e-6))
    have = {tuple(c) for c in cells.tolist()}
    assert all(tuple(c) in have for c in crossed.tolist())


def test_near_copies_stay_together():
    a = torch.zeros(5, 5)
    a[0, 3] = a[3, 0] = 0.8
    a[3, 4] = a[4, 3] = 0.75
    assert groups(a, 0.7) == [0, 1, 2, 0, 0]
    names = [f"shape{i}" for i in range(300)]
    label = [i // 3 for i in range(300)]  # three near copies of each
    parts = split(names, label, 0.2)
    for i in range(0, 300, 3):
        assert len({parts[i], parts[i + 1], parts[i + 2]}) == 1
    assert 0.1 < parts.count("test") / 300 < 0.3
    more = split([*names, "new"], [*label, 100], 0.2)
    assert more[:300] == parts, "new shapes must not move old ones"


def test_split_never_leaves_the_test_part_empty():
    assert sorted(set(split(["a", "b"], [0, 1], 0.01))) == ["test", "train"]


def test_license_rules():
    good = {"object_id": "a", "license": "CC-BY-4.0", "creator": "Someone", "link": "x"}
    assert license_problem(good) == ""
    assert "CC-BY-NC-4.0" in license_problem(good | {"license": "CC-BY-NC-4.0"})
    assert "no license" in license_problem(None)
    assert "creator" in license_problem(good | {"creator": ""})
    assert "opted out" in license_problem(good, opted_out={"a"})


@pytest.mark.parametrize("tool", ["own", "mitsuba"])
def test_views_show_the_l_from_eight_sides(tool):
    if tool == "mitsuba":
        pytest.importorskip("mitsuba")
    out = render_views(l_shape_mesh(), count=8, size=64, tool=tool)
    assert out["views"].shape == (8, 64, 64, 4) and out["cameras"].shape == (8, 4)
    mask = out["views"][0, ..., 3] > 127
    rows, columns = torch.nonzero(mask, as_tuple=True)
    assert columns[rows < rows.min() + 5].float().mean() < columns[rows > 40].float().mean()
    colors = out["views"][0][mask][:, :3].float()
    assert 30 < colors.mean() < 230


def test_prepare_reports_every_file(tmp_path):
    rows = prepare(SAMPLES, tmp_path, grid=32, views=2, pack=True)
    by_name = {row["id"]: row for row in rows}
    assert len(rows) == 11 and sum(row["kept"] for row in rows) == 7
    for name in ("chair_again", "broken_chair"):  # the one with the fewest repairs stays
        assert "copy of chair " in by_name[name]["reason"]
    assert all(row["reason"] for row in rows if not row["kept"])
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["shapes"] == json.loads(json.dumps(rows))
    settings = from_dict({"run": CUSTOM, "data": {"source": "pack", "pack": str(tmp_path)}})
    source = build("shape_source", "pack", settings)
    train, test = source.items("train"), source.items("test")
    assert len(train) + len(test) == 7 and len(test) >= 1 and train.values.shape[1:] == (32,) * 3
    folder = {"run": {"seed": 0}, "data": {"source": "mesh_folder", "folder": str(SAMPLES)}}
    direct = build("shape_source", "mesh_folder", from_dict(folder)).items("train")
    assert torch.equal(direct.values, train.values)
    wrong = from_dict({"run": CUSTOM, "data": {"pack": str(tmp_path), "grid": 16}})
    with pytest.raises(SettingsError, match="32"):
        build("shape_source", "pack", wrong).items("train")


def test_a_pack_hands_over_points_and_photos(tmp_path):
    prepare(SAMPLES, tmp_path, grid=32, views=2, pack=True)
    settings = from_dict({"run": CUSTOM, "data": {"source": "pack", "pack": str(tmp_path)}})
    shapes = build("shape_source", "pack", settings).items("train")
    extra = shapes.extra
    assert extra["surface_points"].shape == (len(shapes), 4096, 3)
    assert extra["sharp_points"].shape == (len(shapes), 1024, 3), "also for round objects"
    assert extra["views"].shape[:2] == (len(shapes), 2) and extra["views"].dtype == torch.uint8


def test_compressed_photos_come_back():
    photos = torch.zeros(2, 32, 32, 4, dtype=torch.uint8)
    photos[0, 8:24, 8:24], photos[1, :16] = 200, 255
    files = []
    for photo in photos:
        out = io.BytesIO()
        Image.fromarray(photo.numpy(), "RGBA").save(out, "WEBP", lossless=True, exact=True)
        files.append(np.frombuffer(out.getvalue(), dtype=np.uint8))
    ends = torch.tensor(np.cumsum([len(f) for f in files]))
    stored = {"views_webp": torch.from_numpy(np.concatenate(files)), "views_ends": ends}
    assert torch.equal(complete(stored)["views"], photos)


def test_shapes_without_a_license_never_enter_a_pack(tmp_path):
    source = tmp_path / "in"
    source.mkdir()
    for name in ("chair", "table"):
        shutil.copy(SAMPLES / f"{name}.glb", source)
    only_clean = prepare(source, tmp_path / "a", grid=16)
    assert all(row["kept"] for row in only_clean) and only_clean[0]["license"] == "unknown"
    packed = prepare(source, tmp_path / "b", grid=16, pack=True)
    assert not any(row["kept"] for row in packed)


def test_the_sample_card_is_complete():
    assert card_problems(read_card(ROOT / "data" / "cards" / "formula-shapes.md")) == []
    assert any("commercial_use" in p for p in card_problems({"commercial_use": False}))
