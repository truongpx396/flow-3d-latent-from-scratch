"""The lopsided "L" must survive every conversion with the right axes, scale and faces."""

import numpy as np
import pytest
import torch

from flow3d.core import conventions as conv


def test_cell_centers_are_indexed_x_y_z_and_stay_inside_the_cube():
    p = conv.cell_centers(4)
    assert p.shape == (4, 4, 4, 3)
    assert torch.allclose(p[0, 0, 0], torch.full((3,), -0.375))
    assert torch.allclose(p[3, 0, 0], torch.tensor([0.375, -0.375, -0.375]))
    assert torch.allclose(p[0, 0, 3], torch.tensor([-0.375, -0.375, 0.375]))


def test_world_and_cell_positions_convert_back_and_forth():
    index = torch.tensor([[0, 5, 31], [7, 0, 2]])
    assert torch.equal(conv.world_to_cell(conv.cell_to_world(index, 32), 32), index)


def test_the_l_shape_has_a_different_size_along_every_axis():
    inside = conv.l_shape_distance(conv.cell_centers(40)) < 0
    size = [int(inside.any(dim=d2).any(dim=d1).sum()) for d1, d2 in ((1, 2), (0, 2), (0, 1))]
    assert size[1] > size[0] > size[2]  # y is the tallest, then x, then z
    assert size[1] == 40  # the longest side is exactly 1


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_the_l_shape_notices_a_flip_along_any_axis(axis):
    d = conv.l_shape_distance(conv.cell_centers(32)) < 0
    assert not torch.equal(d, torch.flip(d, dims=(axis,)))


def test_z_up_files_come_in_standing_up_and_facing_front():
    # In a z-up tool, up is +Z and the front faces -Y.
    up_and_front = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    ours = conv.from_file_axes(up_and_front, "z")
    assert np.allclose(ours, [[0, 1, 0], [0, 0, 1]])
    assert np.allclose(conv.to_file_axes(ours, "z"), up_and_front)


def test_axis_conversion_never_mirrors():
    corner = np.eye(3)
    assert np.isclose(np.linalg.det(conv.from_file_axes(corner, "z")), 1.0)


@pytest.mark.parametrize("suffix", [".glb", ".obj", ".stl", ".ply"])
def test_the_l_shape_survives_a_round_trip_through_files(tmp_path, suffix):
    mesh = conv.l_shape_mesh()
    path = conv.write_mesh(tmp_path / f"l{suffix}", mesh)
    back = conv.read_mesh(path)
    assert np.allclose(back.vertices.min(0), mesh.vertices.min(0), atol=1e-5)
    assert np.allclose(back.vertices.max(0), mesh.vertices.max(0), atol=1e-5)
    assert np.isclose(conv.signed_volume(back), conv.signed_volume(mesh), rtol=1e-4)
    # The heavy corner stays in the same place, so nothing was turned or mirrored.
    assert np.allclose(back.triangle_centers().mean(0), mesh.triangle_centers().mean(0), atol=1e-4)


def test_outward_faces_have_positive_volume():
    mesh = conv.l_shape_mesh()
    assert conv.signed_volume(mesh) > 0
    assert conv.signed_volume(mesh.flipped()) < 0


def test_normalizing_centers_the_shape_and_makes_the_longest_side_one():
    mesh = conv.l_shape_mesh()
    moved = conv.Mesh(mesh.vertices * 7.0 + np.array([3.0, -2.0, 9.0]), mesh.faces)
    fixed, center, scale = conv.normalize(moved)
    size = fixed.vertices.max(0) - fixed.vertices.min(0)
    assert np.isclose(size.max(), 1.0)
    assert np.allclose(fixed.vertices.max(0) + fixed.vertices.min(0), 0.0, atol=1e-9)
    assert np.allclose(fixed.vertices * scale + center, moved.vertices)


def test_colors_convert_to_screen_values_and_back():
    linear = torch.linspace(0, 1, 11)
    assert torch.allclose(conv.srgb_to_linear(conv.linear_to_srgb(linear)), linear, atol=1e-6)
    assert conv.linear_to_srgb(torch.tensor(0.5)).item() == pytest.approx(0.7354, abs=1e-3)


def test_boxes_with_nearly_equal_sides_make_no_slivers():
    boxes = np.array([[[-0.25, 0, 0], [-0.25 + 0.08, 1, 1]], [[-0.17, 0, 0], [0.5, 1, 1]]])
    mesh = conv.boxes_mesh(boxes)
    corners = mesh.vertices[mesh.faces]
    area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=-1
    )
    assert len(mesh.faces) == 20 and area.min() > 0.01
