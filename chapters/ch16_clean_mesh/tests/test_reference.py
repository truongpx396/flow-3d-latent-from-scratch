"""One collapse by hand, closed shapes stay closed, and a painted box survives the whole trip."""

import json

import numpy as np
import pytest
import torch
import trimesh

from flow3d.core.conventions import (
    Mesh,
    boxes_mesh,
    cell_centers,
    l_shape_mesh,
    read_mesh,
    signed_volume,
    srgb_to_linear,
)
from flow3d.core.metrics import mesh_is_closed
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import GridField, build
from flow3d.core.surface import grid_to_mesh, mesh_points
from flow3d.data.clean import weld
from flow3d.geometry.bake import bake, bleed, textured_photo
from flow3d.geometry.cleanup import cleanup, drop_crumbs
from flow3d.geometry.distance import mesh_distance
from flow3d.geometry.export_glb import corner_normals, glb
from flow3d.geometry.lighting import color_error, take_photo
from flow3d.geometry.simplify import (
    best_places,
    collapse_edges,
    quadrics,
    simplify,
    surface_gap,
    to_surface,
)
from flow3d.geometry.unwrap import find_charts, unwrap, unwrap_with_xatlas
from flow3d.simple.toy_furniture import furniture_grids, random_furniture


def box(low=(-0.5, -0.4, -0.3), high=(0.5, 0.4, 0.3)) -> Mesh:
    """A box with 12 triangles."""
    return boxes_mesh(np.array([[low, high]]))


def ball(n: int = 32) -> Mesh:
    """A dense ball."""
    return grid_to_mesh(cell_centers(n).norm(dim=-1) - 0.45)


def settings(**decoder):
    """A small decoder."""
    return from_dict({"run": {"seed": 0}, "decoder": {"name": "clean_mesh"} | decoder})


class ColoredGrid(GridField):
    """The left half is red and rough, the right half blue and metal."""

    def materials(self, points):
        """Two materials."""
        red, blue = torch.tensor([0.6, 0.1, 0.1, 0.9, 0.0]), torch.tensor([0.1, 0.1, 0.6, 0.3, 1.0])
        return torch.where(points[..., :1] < 0, red, blue)


# ---------------------------------------------------------------------------------- by hand


def test_the_price_of_a_move_by_hand():
    """The corner (1, 1, 1) of a box: three planes, and the table from the lesson."""
    mesh = box((0, 0, 0), (1, 1, 1))
    table = quadrics(mesh.vertices, mesh.faces)
    corner = np.abs(mesh.vertices - 1).sum(axis=1).argmin()
    # A side of the box has two triangles of size 0.5. A corner may touch one or both of them.
    touching = [f for f in mesh.faces.tolist() if corner in f]
    sizes = np.zeros(3)
    for face in touching:
        flat = np.ptp(mesh.vertices[face], axis=0) == 0
        sizes[flat] += 0.5
    for place, distances in (((1, 1, 1), (0, 0, 0)), ((0.5, 1, 1), (0.5, 0, 0)),
                             ((0.5, 0.5, 1), (0.5, 0.5, 0))):  # fmt: skip
        x = np.array([*place, 1.0])
        assert x @ table[corner] @ x == pytest.approx((sizes * np.square(distances)).sum())


def test_an_edge_on_a_flat_side_is_free_and_an_edge_around_a_corner_is_not():
    flat = np.array([[0, 0, 1.0], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    q = quadrics(flat, np.array([[0, 1, 2], [0, 2, 3]]))
    price, place = best_places(q[[0]] + q[[1]], flat[[0]], flat[[1]])
    assert price[0] < 1e-3 and place[0] == pytest.approx([0.5, 0, 1], abs=1e-6)
    mesh = box()
    q = quadrics(mesh.vertices, mesh.faces)
    a, b = mesh.faces[0, 0], mesh.faces[0, 1]
    assert best_places(q[[a]] + q[[b]], mesh.vertices[[a]], mesh.vertices[[b]])[0][0] > 1e-2


# ---------------------------------------------------------------------------------- cleanup


def test_crumbs_go_and_large_pieces_stay():
    two = boxes_mesh(np.array([[[-0.5, -0.5, -0.5], [0, 0.5, 0.5]], [[0.2, 0, 0], [0.23, 0.03, 0.03]],
                               [[0.3, -0.5, -0.5], [0.5, 0.5, 0.5]]]))  # fmt: skip
    done = []
    kept = drop_crumbs(two, done)
    assert done == ["removed 1 loose pieces"]
    assert signed_volume(kept) == pytest.approx(0.5 + 0.2)


@pytest.mark.parametrize("seed", range(6))
def test_a_hole_with_any_rim_is_closed(seed):
    """A cut can leave a rim that touches itself. It counts as two holes then."""
    mesh = ball()
    middle = mesh.triangle_centers()
    random = np.random.default_rng(seed)
    gone = np.abs(middle - middle[random.integers(len(middle))]).max(axis=1) < 0.07
    gone |= random.random(len(gone)) < 0.02  # single triangles here and there
    fixed, repairs = cleanup(Mesh(mesh.vertices, mesh.faces[~gone]))
    assert mesh_is_closed(fixed), repairs
    assert signed_volume(fixed) == pytest.approx(signed_volume(mesh), rel=0.03)


# ---------------------------------------------------------------------------------- simplify


@pytest.mark.parametrize("wanted", [1000, 300])
def test_a_closed_shape_stays_closed_and_keeps_its_form(wanted):
    mesh = grid_to_mesh(furniture_grids(random_furniture(1, 7, ("chair",)), 32)[0])
    small = simplify(mesh, wanted)
    assert abs(len(small.faces) / wanted - 1) < 0.05
    assert mesh_is_closed(small) and signed_volume(small) > 0
    gap = surface_gap(mesh, small)
    assert gap["average"] < 0.6 and gap["worst"] < 4


def test_a_dense_box_needs_only_few_triangles():
    """All corners in the middle of a side are free. 12 triangles are the limit."""
    grid = furniture_grids(random_furniture(1, 0, ("shelf",)), 32)
    corners = cell_centers(32).abs() - torch.tensor([0.4, 0.3, 0.2])
    mesh = grid_to_mesh(corners.amax(dim=-1) + 0 * grid[0])
    small = collapse_edges(mesh, 60)
    assert surface_gap(mesh, small)["average"] < 0.3 and mesh_is_closed(small)


def test_fast_distances_are_exact():
    mesh = l_shape_mesh()
    points = torch.rand(400, 3, generator=torch.Generator().manual_seed(0)) - 0.5
    for other in (mesh, ball()):
        assert torch.allclose(to_surface(points, other), mesh_distance(points, other), atol=1e-6)


def test_against_the_compiled_tool():
    fast = pytest.importorskip("fast_simplification")
    mesh = grid_to_mesh(furniture_grids(random_furniture(1, 3), 48)[0])
    points, faces = fast.simplify(mesh.vertices.astype("f4"), mesh.faces.astype("i4"), 0.9)
    theirs = surface_gap(mesh, Mesh(points.astype(float), faces.astype(np.int64)))
    ours = surface_gap(mesh, collapse_edges(mesh, len(faces)))
    assert ours["average"] < 1.5 * theirs["average"] + 0.02


# ---------------------------------------------------------------------------------- texture


@pytest.mark.parametrize("tool", ["ours", "xatlas"])
def test_charts_do_not_overlap_and_keep_their_proportions(tool):
    if tool == "xatlas":
        pytest.importorskip("xatlas")
    mesh = simplify(grid_to_mesh(furniture_grids(random_furniture(1, 5), 32)[0]), 500)
    places, count = (unwrap if tool == "ours" else unwrap_with_xatlas)(mesh, 256)
    assert places.shape == (len(mesh.faces), 3, 2) and 6 <= count < 200
    assert places.min() >= 0 and places.max() <= 1
    _, twice = bake(mesh, places, lambda p: torch.zeros(len(p), 5), 256)
    assert twice < 0.01


def test_a_box_has_six_charts():
    way, chart = find_charts(box())
    assert chart.max() == 5 and sorted(np.bincount(way)) == [2] * 6


def test_colors_run_into_the_gap():
    picture, known = torch.zeros(16, 16, 1), torch.zeros(16, 16, dtype=torch.bool)
    known[4:8, 4:8], picture[4:8, 4:8] = True, 0.7
    out = bleed(picture, known, steps=3)
    assert torch.allclose(out[1:11, 1:11], torch.tensor(0.7)) and out[0, 0].item() == pytest.approx(0.7)


def test_sharp_edges_stay_sharp_and_round_ones_get_smooth():
    mesh = box()
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    flat = np.cross(b - a, c - a)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    assert np.allclose(corner_normals(mesh), flat[:, None])
    round_one = ball(24)
    outward = round_one.vertices[round_one.faces]
    outward = outward / np.linalg.norm(outward, axis=-1, keepdims=True)
    assert ((corner_normals(round_one) * outward).sum(-1) > 0.98).mean() > 0.98


# ---------------------------------------------------------------------------------- the file


def test_a_painted_box_survives_the_whole_trip(tmp_path):
    """Export it, and read it with trimesh. Shape, colors and materials must be right."""
    corners = cell_centers(32).abs() - torch.tensor([0.45, 0.3, 0.2])
    field = ColoredGrid(corners.amax(dim=-1)[None])
    decoder = build("decoder", "clean_mesh", settings(faces=300, texture=256))
    path = decoder.export(field, tmp_path / "box.glb")
    back = trimesh.load_scene(path).to_mesh()
    assert np.ptp(back.vertices, axis=0) == pytest.approx([0.9, 0.6, 0.4], abs=0.03)
    paint = back.visual.material
    spot = ((back.visual.uv * [1, -1] + [0, 1]) * 256).astype(int).clip(0, 255)
    color = np.asarray(paint.baseColorTexture.convert("RGB"))[spot[:, 1], spot[:, 0]] / 255
    surface = np.asarray(paint.metallicRoughnessTexture)[spot[:, 1], spot[:, 0]] / 255
    ours = torch.cat([srgb_to_linear(torch.tensor(color)), torch.tensor(surface[:, 1:])], dim=1)
    points = torch.tensor(back.vertices, dtype=torch.float32)
    clear = points[:, 0].abs() > 0.02  # not on the border between both materials
    assert clear.sum() > 20
    assert torch.allclose(ours[clear].float(), field.materials(points)[clear], atol=0.02)
    assert mesh_is_closed(weld(read_mesh(path), []))


def test_the_text_of_a_file_follows_the_standard():
    mesh = l_shape_mesh()
    content = glb(mesh, corner_normals(mesh), facts={"triangles": len(mesh.faces)})
    assert content[:4] == b"glTF" and int.from_bytes(content[8:12], "little") == len(content)
    length = int.from_bytes(content[12:16], "little")
    text = json.loads(content[20 : 20 + length])
    assert length % 4 == 0 and len(content) % 4 == 0
    assert text["asset"]["extras"] == {"generated": True, "triangles": len(mesh.faces)}
    for view in text["bufferViews"]:
        assert view["byteOffset"] % 4 == 0
    first = text["accessors"][0]
    assert first["min"] == pytest.approx(mesh.vertices.min(0).tolist())
    assert "textures" not in text  # without materials, it needs no pictures


def test_the_photo_from_the_file_matches_the_field():
    mesh = ball(48)
    field = ColoredGrid(torch.zeros(1, 2, 2, 2))
    small = simplify(mesh, 1500)
    places, _ = unwrap(small, 512)
    texture, _ = bake(small, places, lambda p: field.materials(p[None])[0], 512)
    ours = textured_photo(small, places, corner_normals(small), texture)
    true = take_photo(mesh, lambda p: field.materials(p[None])[0])
    assert ((ours[..., 3] > 0) == (true[..., 3] > 0)).float().mean() > 0.99
    assert color_error(true, ours) < 3


def test_the_report_and_an_empty_shape(tmp_path):
    decoder = build("decoder", "clean_mesh", settings(faces=200, texture=64))
    field = GridField(furniture_grids(random_furniture(1, 1), 32))
    decoder.export(field, tmp_path / "toy.glb")
    assert decoder.facts["triangles before"] > decoder.facts["triangles"] == 200
    assert 0 < decoder.facts["average gap in %"] <= decoder.facts["worst gap in %"]
    with pytest.raises(ValueError, match="empty"):
        decoder.export(GridField(torch.ones(1, 32, 32, 32)), tmp_path / "nothing.glb")
    with pytest.raises(SettingsError, match=r"decoder\.faces"):
        settings(faces=0)


def test_points_on_the_small_mesh_lie_on_the_old_one():
    mesh = ball()
    small = simplify(mesh, 400)
    points, _ = mesh_points(small, 500, torch.Generator().manual_seed(0))
    assert (points.norm(dim=-1) - 0.45).abs().max() < 0.02
