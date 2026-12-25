"""Points to vectors by hand, no order anywhere, and a shape that can be read at any point."""

import math

import pytest
import torch

from flow3d.core.conventions import cell_centers, cell_to_world, l_shape_distance
from flow3d.core.metrics import overlap
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import GridField, build
from flow3d.geometry.points import farthest_points
from flow3d.models.vecset_autoencoder import (
    far_points,
    point_waves,
    seen_points,
    surface_from_grid,
    training_places,
)
from flow3d.nn.attention import attention
from flow3d.simple.toy_furniture import ToyFurniture
from flow3d.train.optim import Muon


def settings(**autoencoder):
    chosen = {"name": "vecset", "latent_tokens": 16, "latent_channels": 8, "width": 48}
    data = {"source": "toy_furniture", "train_shapes": 6, "test_shapes": 2}
    return from_dict({"run": {"seed": 0}, "data": data, "autoencoder": chosen | autoencoder})


def coder(**autoencoder):
    torch.manual_seed(0)
    return build("autoencoder", "vecset", settings(**autoencoder)).eval()


def shapes(split="train") -> GridField:
    return ToyFurniture(settings()).items(split)


def test_three_points_become_two_vectors_by_hand():
    q = torch.tensor([[0.0], [math.log(2)]])
    k = torch.tensor([[0.0], [0.0], [1.0]])
    v = torch.tensor([[12.0, 0], [0, 12], [12, 0]])
    mixed, shares = attention(q, k, v)
    assert torch.allclose(shares, torch.tensor([[1 / 3, 1 / 3, 1 / 3], [0.25, 0.25, 0.5]]))
    assert torch.allclose(mixed, torch.tensor([[8.0, 4.0], [9.0, 3.0]]))
    order = [2, 0, 1]
    assert torch.allclose(attention(q, k[order], v[order])[0], mixed)


def test_the_order_of_the_points_does_not_matter():
    model, some = coder(), shapes()
    points, normals = seen_points(some, 512, 128, shuffle=False)
    # Two corners of a chair can be exactly equally far away. A tiny push avoids such ties.
    points = points + 1e-3 * torch.randn_like(points)
    order = torch.randperm(points.shape[1])
    a = model.encoder(points, normals, 16)[0]
    b = model.encoder(points[:, order], normals[:, order], 16)[0]
    assert torch.allclose(a, b, atol=1e-4)


def test_few_vectors_are_the_first_of_many():
    model, some = coder(), shapes()
    points, normals = seen_points(some, 512, 128, shuffle=False)
    many, few = (model.encoder(points, normals, n)[0] for n in (16, 4))
    assert torch.allclose(many[:, :4], few, atol=1e-5)


def test_the_order_of_the_vectors_does_not_matter_for_the_shape():
    model, some = coder(), shapes()
    latent = model.encode(some)
    turned = latent.with_tokens(latent.tokens[:, torch.randperm(16)])
    points = torch.rand(len(some), 50, 3) - 0.5
    a, b = (model.decode(x).distance(points) for x in (latent, turned))
    assert torch.allclose(a, b, atol=1e-5)


def test_a_shape_can_be_read_at_any_point_and_on_any_grid():
    model, some = coder(), shapes()
    field = model.decode(model.encode(some))
    assert field.values.shape == some.values.shape
    cell = torch.tensor([3, 17, 30])
    here = cell_to_world(cell, 32).expand(len(some), 1, 3)
    assert torch.allclose(field.distance(here)[:, 0], field.values[:, 3, 17, 30], atol=1e-5)
    assert field.on_grid(20).shape == (len(some), 20, 20, 20)
    between = field.distance(torch.rand(len(some), 7, 3) - 0.5)
    assert between.shape == (len(some), 7) and between.isfinite().all()


def test_farthest_points_agree_with_chapter_02():
    torch.manual_seed(1)
    points = torch.rand(3, 80, 3) - 0.5
    chosen = far_points(points, 12)
    for b in range(3):
        first = int(points[b].norm(dim=-1).argmax())
        order = torch.tensor([first, *[i for i in range(80) if i != first]])
        assert torch.equal(order[farthest_points(points[b][order], 12)], chosen[b])


def test_waves_tell_close_points_apart():
    a = torch.tensor([[0.1, 0.2, 0.3], [0.102, 0.2, 0.3]])
    waves = point_waves(a)
    assert (waves[0] - waves[1]).abs().max() > 20 * (a[0] - a[1]).abs().max()


def test_surface_points_of_a_grid():
    grid = l_shape_distance(cell_centers(48))[None]
    points, normals = surface_from_grid(grid, 600)
    assert l_shape_distance(points[0]).abs().mean() < 0.003
    assert torch.allclose(normals.norm(dim=-1), torch.ones(1, 600), atol=1e-4)
    outward = l_shape_distance(points[0] + 0.03 * normals[0])
    assert (outward > 0).float().mean() > 0.95
    again = surface_from_grid(grid, 600)[0]
    assert torch.equal(points, again), "the same grid always gives the same points"


def test_training_places_know_the_true_distance():
    grids = GridField(shapes().values)  # as from a source without exact distances
    places, truth = training_places(grids, 200)
    assert places.shape == (6, 200, 3)
    assert torch.allclose(grids.distance(places), truth, atol=1e-5)
    on_centers = ((places + 0.5) * 32 - 0.5) % 1
    assert on_centers.std() > 0.2, "places between the cell centers, or the surface gets ripples"
    near = (truth[:, :100].abs() < 0.1).float().mean()
    assert near == 1, "the first half lies near the surface"
    stored = GridField(grids.values, {"query_points": places, "query_distance": truth})
    some, exact = training_places(stored, 50)
    assert some.shape == (6, 50, 3) and exact.shape == (6, 50)


def test_overfits_one_shape():
    model, one = coder(width=64), shapes()[0]
    batch = one[torch.zeros(8, dtype=torch.long)]
    optimizer = Muon(model.parameters(), lr=6e-3)
    model.train()
    for step in range(200):
        for group in optimizer.param_groups:
            group["lr"] = 6e-3 * (1 - 0.95 * step / 200)
        loss = model.loss(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        rebuilt = model.eval().decode(model.encode(one)).values
    assert overlap(rebuilt, one.values).item() > 0.9


def test_wrong_vector_counts_are_refused():
    with pytest.raises(SettingsError, match="latent_tokens"):
        coder(latent_tokens=0)
