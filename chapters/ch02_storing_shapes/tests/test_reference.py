"""Hand-worked distances, and every conversion against exact values or a trusted tool."""

import numpy as np
import pytest
import torch

from flow3d.core.conventions import (
    Mesh,
    cell_centers,
    l_shape_distance,
    l_shape_mesh,
    signed_volume,
)
from flow3d.core.metrics import mesh_is_closed
from flow3d.geometry.distance import mesh_distance, sphere_distance, triangle_distance
from flow3d.geometry.inside import inside, signed_distance, winding_number
from flow3d.geometry.marching_cubes import marching_cubes
from flow3d.geometry.points import farthest_points, sample_surface
from flow3d.geometry.render import render
from flow3d.geometry.voxels import mesh_to_grid, voxels_to_mesh


def ball(n):
    return sphere_distance(cell_centers(n), 0.4)


def somewhere(count, seed=0):
    return torch.rand(count, 3, generator=torch.Generator().manual_seed(seed)) - 0.5


def test_hand_worked_triangle_distances():
    """The triangle (0,0,0), (4,0,0), (0,3,0) and four points from the lesson."""
    corners = torch.tensor([[[0.0, 0, 0], [4, 0, 0], [0, 3, 0]]])
    points = torch.tensor([[1.0, 1, 2], [2, -1, 0], [5, 0, 0], [4, 3, 0]])
    got = triangle_distance(points, corners)[:, 0]
    assert torch.allclose(got, torch.tensor([2.0, 1.0, 1.0, 2.4]), atol=1e-5)


def test_sphere_distance():
    points = torch.tensor([[0.0, 0, 0], [0.4, 0, 0], [0, 1, 0]])
    assert torch.allclose(sphere_distance(points, 0.4), torch.tensor([-0.4, 0.0, 0.6]))


def test_distance_to_the_l_matches_the_formula():
    points, mesh = somewhere(3000), l_shape_mesh()
    exact = l_shape_distance(points)
    out = exact > 0  # inside, the formula can be too close to zero
    assert torch.allclose(mesh_distance(points, mesh)[out], exact[out], atol=1e-5)
    assert torch.equal(inside(points, mesh), exact < 0)


def test_winding_number_is_one_inside_and_zero_outside():
    points = torch.tensor([[-0.2, 0.3, -0.1], [0.4, 0.4, 0.4]])
    mesh = l_shape_mesh()
    assert torch.allclose(winding_number(points, mesh), torch.tensor([1.0, 0.0]), atol=1e-4)
    flipped = winding_number(points, mesh.flipped())
    assert torch.allclose(flipped, torch.tensor([-1.0, 0.0]), atol=1e-4)


def test_against_libigl():
    igl = pytest.importorskip("igl")
    points, mesh = somewhere(2000, 1), marching_cubes(ball(12))
    v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    p = points.double().numpy()
    square = igl.point_mesh_squared_distance(p, v, f)[0]
    ours = mesh_distance(points, mesh).numpy()
    assert np.allclose(ours, np.sqrt(square), atol=1e-5)
    theirs = igl.winding_number(v, f, p)
    assert np.allclose(winding_number(points, mesh).numpy(), theirs, atol=1e-3)


@pytest.mark.parametrize("name", ["ball", "l"])
def test_marching_cubes_matches_scikit_image(name):
    from flow3d.core.surface import grid_to_mesh

    grid = ball(24) if name == "ball" else l_shape_distance(cell_centers(24))
    ours, theirs = marching_cubes(grid), grid_to_mesh(grid)
    assert len(ours.vertices) == len(theirs.vertices)

    def order(v):
        v = np.asarray(v).round(4) + 0.0
        return v[np.lexsort(v.T)]

    assert np.allclose(order(ours.vertices), order(theirs.vertices), atol=2e-4)
    assert signed_volume(ours) == pytest.approx(signed_volume(theirs), rel=2e-3)


def test_marching_cubes_is_closed_even_for_noise():
    """Random grids contain all 256 cases, also the unclear ones."""
    for seed in range(5):
        noise = torch.randn(14, 14, 14, generator=torch.Generator().manual_seed(seed))
        mesh = marching_cubes(noise)
        edges = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
        forward, counts = np.unique(edges, axis=0, return_counts=True)
        back, back_counts = np.unique(edges[:, ::-1], axis=0, return_counts=True)
        assert np.array_equal(forward, back) and np.array_equal(counts, back_counts)
        assert signed_volume(mesh) > 0


def test_empty_grid_gives_an_empty_mesh():
    assert len(marching_cubes(torch.ones(8, 8, 8)).faces) == 0


def test_the_l_survives_every_conversion():
    """Mesh -> grid -> mesh, voxels -> mesh, and points: nothing turns, flips or moves."""
    mesh, n = l_shape_mesh(), 40  # 40 cells: every wall of the "L" lies between two cells
    grid = mesh_to_grid(mesh, n)
    centers = cell_centers(n)
    assert torch.equal(grid < 0, l_shape_distance(centers) < 0)
    volume = signed_volume(mesh)
    blocks = voxels_to_mesh(grid < 0)
    assert mesh_is_closed(blocks)
    assert signed_volume(blocks) == pytest.approx(volume, rel=1e-6)
    assert np.allclose(blocks.vertices.min(0), mesh.vertices.min(0))
    assert np.allclose(blocks.vertices.max(0), mesh.vertices.max(0))
    smooth = marching_cubes(grid)
    assert mesh_is_closed(smooth)
    assert signed_volume(smooth) == pytest.approx(volume, rel=0.02)
    points, normals = sample_surface(mesh, 2000, torch.Generator().manual_seed(0))
    assert l_shape_distance(points).abs().max() < 1e-6
    assert l_shape_distance(points + 0.01 * normals).min() > 0


def test_surface_points_match_the_shared_version():
    from flow3d.core.surface import mesh_points

    ours = sample_surface(l_shape_mesh(), 500, torch.Generator().manual_seed(3))
    theirs = mesh_points(l_shape_mesh(), 500, torch.Generator().manual_seed(3))
    assert torch.allclose(ours[0], theirs[0]) and torch.allclose(ours[1], theirs[1])


def test_farthest_points_spread_out():
    points = somewhere(2000)
    chosen = points[farthest_points(points, 64)]
    gap = torch.cdist(chosen, chosen).fill_diagonal_(9).min()
    random_gap = torch.cdist(points[:64], points[:64]).fill_diagonal_(9).min()
    assert gap > 3 * random_gap


def test_renderer_depth_and_size():
    """A ball of radius 0.4, seen from distance 2, has its nearest point at depth 1.6."""
    picture = render(marching_cubes(ball(32)), size=96, turn=0, tilt=0, distance=2.0)
    seen = picture["mask"]
    assert picture["depth"][seen].min() == pytest.approx(1.6, abs=0.01)
    assert torch.allclose(seen.float(), seen.flip(1).float(), atol=1) and 0.2 < seen.float().mean()
    middle = picture["normal"][48, 48]
    assert middle[2] > 0.98


def test_renderer_shows_the_l_the_right_way_round():
    """From the front, the tall arm is on the left and the medium arm points right."""
    mask = render(l_shape_mesh(), size=64, turn=0, tilt=0)["mask"]
    rows, columns = torch.nonzero(mask, as_tuple=True)
    top = columns[rows < rows.min() + 5].float().mean()
    bottom = columns[rows > rows.max() - 5].float().mean()
    assert top < 28 < bottom


def test_open_mesh_still_has_an_inside():
    """One missing triangle: the winding number stays near 1, instead of failing."""
    mesh = marching_cubes(ball(16))
    broken = Mesh(mesh.vertices, mesh.faces[1:])
    points = somewhere(500) * 0.4
    assert inside(points, broken).float().mean() > 0.99
    assert (signed_distance(points, broken) < 0).float().mean() > 0.99
