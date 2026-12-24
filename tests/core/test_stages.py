"""Shared data types and the stage registry."""

import pytest
import torch

from flow3d.core import stages
from flow3d.core.conventions import cell_centers, l_shape_distance


def test_a_grid_field_gives_back_its_own_values_at_cell_centers():
    grid = l_shape_distance(cell_centers(16))[None]
    field = stages.GridField(grid)
    points = cell_centers(16).reshape(1, -1, 3)
    assert torch.allclose(field.distance(points).view(1, 16, 16, 16), grid, atol=1e-5)


def test_a_grid_field_blends_between_centers_along_the_right_axis():
    grid = cell_centers(8)[None, ..., 0]  # the value is the x position
    points = torch.tensor([[[0.1, 0.3, -0.2], [-0.25, 0.0, 0.4]]])
    assert torch.allclose(stages.GridField(grid).distance(points), points[..., 0], atol=1e-6)


def test_latent_scaling_can_be_undone():
    raw = torch.randn(2, 3, 4) * 5 + 2
    mean, std = raw.mean((0, 1)), raw.std((0, 1))
    latent = stages.Latent((raw - mean) / std, mean=mean, std=std)
    assert torch.allclose(latent.raw(), raw, atol=1e-5)


def test_later_stages_name_their_chapter_and_typos_get_a_hint():
    with pytest.raises(ValueError, match="chapter 13"):
        stages.find("autoencoder", "sparse")
    with pytest.raises(ValueError, match="Did you mean 'simple'"):
        stages.find("autoencoder", "simpel")
