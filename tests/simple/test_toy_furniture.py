"""Toy furniture: exact distances, closed parts, and photos that match the grids."""

import numpy as np
import pytest
import torch

from flow3d.core.conventions import cell_centers, signed_volume
from flow3d.core.metrics import mesh_is_closed, pieces
from flow3d.core.settings import SettingsError, from_dict
from flow3d.simple.toy_furniture import (
    BOX,
    CYLINDER,
    KINDS,
    PARTS,
    Furniture,
    ToyFurniture,
    distance,
    furniture_grids,
    furniture_mesh,
    materials,
    part_meshes,
    query_samples,
    random_furniture,
    surface_samples,
)


def two_parts() -> Furniture:
    """A box on the left, and a standing cylinder on the right."""
    form = torch.zeros(1, PARTS, dtype=torch.long)
    form[0, :2] = torch.tensor([BOX, CYLINDER])
    center, half = torch.zeros(1, PARTS, 3), torch.ones(1, PARTS, 3)
    center[0, 0], half[0, 0] = torch.tensor([-0.3, 0, 0]), torch.tensor([0.1, 0.2, 0.1])
    center[0, 1], half[0, 1] = torch.tensor([0.3, 0, 0]), torch.tensor([0.2, 0.1, 0.2])
    paint = torch.zeros(1, PARTS, 5)
    paint[0, 0, 0] = paint[0, 1, 1] = 1.0
    return Furniture(torch.zeros(1, dtype=torch.long), form, center, half, paint)


def test_distances_by_hand():
    points = torch.tensor([
        [-0.3, 0.5, 0.0],  # 0.3 above the box
        [-0.3, 0.0, 0.0],  # the middle of the box, 0.1 from its nearest side
        [0.3, 0.0, 0.5],  # 0.3 in front of the cylinder
        [0.3, 0.13, 0.24],  # 0.04 in front of it and 0.03 above it: 0.05 from its rim
    ])  # fmt: skip
    found = distance(two_parts(), points[None])[0]
    assert torch.allclose(found, torch.tensor([0.3, -0.1, 0.3, 0.05]), atol=1e-6)


def test_each_place_has_the_material_of_the_nearest_part():
    points = torch.tensor([[[-0.45, 0.0, 0.0], [0.45, 0.0, 0.0]]])
    assert materials(two_parts(), points)[0, :, :2].tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_objects_fill_the_cube_and_hold_together():
    grids = furniture_grids(random_furniture(60, 3), 32)
    assert all(pieces(g) == 1 for g in grids)
    meshes = [furniture_mesh(random_furniture(60, 3), i) for i in range(60)]
    size = np.array([m.vertices.max(0) - m.vertices.min(0) for m in meshes])
    middle = np.array([m.vertices.max(0) + m.vertices.min(0) for m in meshes])
    assert np.allclose(size.max(1), 1) and np.allclose(middle, 0, atol=1e-6)


def test_every_kind_can_be_made_alone():
    for i, kind in enumerate(KINDS):
        some = random_furniture(5, i, (kind,))
        assert some.names() == [kind] * 5
        assert (some.paint >= 0).all() and (some.paint <= 1).all()


def test_part_meshes_are_closed_and_look_outward():
    for mesh, paint in part_meshes(two_parts(), 0):
        assert mesh_is_closed(mesh) and signed_volume(mesh) > 0
        assert len(paint) == 5


def test_backs_are_at_the_back():
    # The front faces +Z, so the tall back of a chair lies at negative z.
    grid = furniture_grids(random_furniture(1, 0, ("chair",)), 32)[0]
    top = cell_centers(32)[grid < 0]
    assert top[top[:, 1] > 0.3][:, 2].mean() < 0


def test_the_source_knows_its_kinds():
    raw = {"run": {"seed": 0}, "data": {"source": "toy_furniture", "categories": ["chiar"]}}
    with pytest.raises(SettingsError, match="chair"):
        ToyFurniture(from_dict(raw))
    raw["data"] |= {"categories": ["lamp"], "train_shapes": 3}
    assert len(ToyFurniture(from_dict(raw)).meshes("train")) == 3


def test_surface_points_are_exact_and_even():
    some = random_furniture(20, 5)
    points, normals = surface_samples(some, 500, seed=0)
    assert distance(some, points).abs().max() < 1e-3
    assert torch.allclose(normals.norm(dim=-1), torch.ones(20, 500), atol=1e-5)
    outside = distance(some, points + 0.004 * normals)
    assert (outside > 0.003).float().mean() > 0.97, "normals point outward"
    # A long flat box: the share of points on its large sides must match their area.
    flat = two_parts()
    flat.form[0, 1] = 0
    _, normals = surface_samples(flat, 20_000, seed=1)
    area = torch.tensor([0.2 * 0.1, 0.1 * 0.1, 0.2 * 0.1])  # sides across x, y and z
    assert torch.allclose(normals.abs().mean((0, 1)), area / area.sum(), atol=0.02)


def test_edge_points_lie_where_two_sides_meet():
    flat = two_parts()
    points, _ = surface_samples(flat, 2000, seed=0, edges=True)
    left = points[points[..., 0] < 0] - flat.center[0, 0]
    at_limit = (left.abs() - flat.half[0, 0]).abs() < 1e-5
    assert (at_limit.sum(-1) >= 2).all()
    right = points[points[..., 0] > 0] - flat.center[0, 1]
    assert torch.allclose(right[:, 0::2].norm(dim=-1), torch.tensor(0.2), atol=1e-5)
    assert torch.allclose(right[:, 1].abs(), torch.tensor(0.1), atol=1e-5)


def test_places_for_training_have_exact_distances():
    some = random_furniture(9, 5)
    places, truth = query_samples(some, 400, seed=0)
    assert places.shape == (9, 400, 3) and places.abs().max() <= 0.5
    assert torch.allclose(distance(some, places), truth)
    assert (truth[:, :200].abs() < 0.15).all(), "the first half lies near the surface"
