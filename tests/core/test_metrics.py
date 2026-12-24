"""Scores on spheres, whose right answers are known."""

import math

import numpy as np
import pytest
import torch

from flow3d.core import metrics
from flow3d.core.conventions import Mesh, cell_centers
from flow3d.core.surface import grid_to_mesh


def ball(radius, n=48, center=(0.0, 0.0, 0.0)):
    return (cell_centers(n) - torch.tensor(center)).norm(dim=-1) - radius


def test_overlap_of_a_small_ball_inside_a_big_one():
    small, big = ball(0.2)[None], ball(0.4)[None]
    assert metrics.overlap(small, big).item() == pytest.approx(0.2**3 / 0.4**3, abs=0.01)
    assert metrics.overlap(big, big).item() == 1.0


def test_overlap_of_two_empty_shapes_is_zero_not_an_error():
    empty = torch.ones(1, 8, 8, 8)
    assert metrics.overlap(empty, empty).item() == 0


def test_surface_points_cover_the_ball_evenly_and_point_outward():
    points, outward = metrics.surface_points(ball(0.35), 8000)
    assert points.shape == outward.shape == (8000, 3)
    assert (points.norm(dim=-1) - 0.35).abs().max() < 0.002
    assert points.mean(0).abs().max() < 0.01  # as many points on every side
    assert (points[:, 1].abs() < 0.175).float().mean() == pytest.approx(0.5, abs=0.02)
    assert ((outward * points).sum(-1) / 0.35).min() > 0.98


def test_two_balls_inside_each_other_are_their_gap_apart():
    # From every point the nearest partner is 0.1 away, so both directions add up to 0.2.
    scores = metrics.shape_scores(ball(0.3), ball(0.4))
    assert scores["chamfer"] == pytest.approx(0.2, abs=0.005)
    assert scores["fscore"] == 0.0
    assert scores["normal_error_deg"] < 5


def test_same_ball_scores_perfect():
    scores = metrics.shape_scores(ball(0.4), ball(0.4))
    assert scores["fscore"] > 0.999 and scores["chamfer"] < 0.02
    assert scores["normal_error_deg"] < 4


def test_fscore_counts_both_directions():
    # One of two equal balls is missing. Every point of the single ball has a partner,
    # but only half of the points of the pair do.
    left, right = ball(0.2, center=(-0.25, 0, 0)), ball(0.2, center=(0.25, 0, 0))
    f = metrics.shape_scores(left, torch.minimum(left, right))["fscore"]
    assert f == pytest.approx(2 * 1.0 * 0.5 / 1.5, abs=0.02)


def test_empty_shape_gets_the_worst_score():
    scores = metrics.shape_scores(torch.ones(8, 8, 8), ball(0.4, 8))
    assert scores == {"fscore": 0.0, "chamfer": 1.0, "normal_error_deg": 180.0}


def test_nearest_training_shape_finds_the_copy():
    training = torch.stack([ball(r, 24) for r in (0.2, 0.3, 0.4)])
    best, which = metrics.nearest_training_shape(ball(0.3, 24)[None], training)
    assert which.item() == 1 and best.item() == 1.0


def test_pieces():
    two = torch.minimum(ball(0.15, center=(-0.25, 0, 0)), ball(0.15, center=(0.25, 0, 0)))
    assert (metrics.pieces(ball(0.3)), metrics.pieces(two)) == (1, 2)


def test_closed_mesh_and_a_mesh_with_a_hole():
    mesh = grid_to_mesh(ball(0.4, 24))
    assert metrics.mesh_is_closed(mesh)
    assert not metrics.mesh_is_closed(Mesh(mesh.vertices, mesh.faces[1:]))
    flipped = np.concatenate([mesh.faces[:1, ::-1], mesh.faces[1:]])
    assert not metrics.mesh_is_closed(Mesh(mesh.vertices, flipped))


def test_range_holds_the_mean_and_shrinks_with_more_values():
    g = torch.Generator().manual_seed(0)
    few = metrics.average_with_range(torch.randn(20, generator=g))
    many = metrics.average_with_range(torch.randn(2000, generator=g))
    for r in (few, many):
        assert r["low"] <= r["mean"] <= r["high"]
    width = many["high"] - many["low"]
    assert width == pytest.approx(2 * 1.96 / math.sqrt(2000), rel=0.15)
    assert width < few["high"] - few["low"]
