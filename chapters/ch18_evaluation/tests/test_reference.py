"""Every score against a case with a known answer."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flow3d.core.conventions import Mesh, boxes_mesh, cell_centers, l_shape_mesh, write_mesh
from flow3d.core.device import seeded
from flow3d.core.metrics import overlap_matrix, shape_scores
from flow3d.core.stages import Latent
from flow3d.core.surface import grid_to_mesh
from flow3d.eval.compare import as_table, compare_scores, difference, race
from flow3d.eval.copying import copying
from flow3d.eval.image_match import SIZE, outline_match, outlines, photo_outline
from flow3d.eval.mesh_health import health
from flow3d.eval.shape import f_score, nearest, shape_error
from flow3d.eval.sharp import edge_gap, sharp_edge_points
from flow3d.eval.variety import variety
from flow3d.geometry.render import render
from flow3d.simple.toy_furniture import furniture_grids, furniture_mesh, random_furniture


def box(half: float) -> Mesh:
    return boxes_mesh(np.array([[[-half] * 3, [half] * 3]]))


# ---------------------------------------------------------------------------------- one shape


def test_f_score_from_the_paper():
    true = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])
    new = torch.tensor([[0.0], [0.1], [1.1], [2.0], [9.0]])
    ours = f_score(nearest(true, new)[0], nearest(new, true)[0], 0.2)
    assert ours == pytest.approx(2 * 0.6 * 0.8 / 1.4)


def test_nearest_agrees_with_a_search_tree():
    from scipy.spatial import cKDTree

    a, b = torch.rand(2, 900, 3, generator=seeded(0))
    far, which = nearest(a, b)
    theirs, _ = cKDTree(b.numpy()).query(a.numpy())
    assert np.allclose(far, theirs, atol=5e-4)  # cdist trades a few digits for speed
    assert np.allclose((a - b[which]).norm(dim=1), theirs, atol=5e-4)


def test_a_larger_box_has_known_distances():
    s = shape_error(box(0.3), box(0.33))
    assert s["fscore_1pct"] < 0.02 and s["fscore_5pct"] > 0.99
    # The sides are 0.03 apart. Only near the edges of the larger box is the way longer.
    assert 0.06 < s["chamfer"] < 0.068
    assert 0.0519 < s["worst"] < 0.065  # a corner is 0.03 * sqrt(3) away, and points add a bit
    assert s["normal_error_deg"] < 6


def test_agrees_with_the_simple_scores():
    a, b = furniture_grids(random_furniture(2, 5), 48)
    ours = shape_error(grid_to_mesh(a), grid_to_mesh(b))
    theirs = shape_scores(a, b)
    assert ours["fscore_2pct"] == pytest.approx(theirs["fscore"], abs=0.04)
    assert ours["chamfer"] == pytest.approx(theirs["chamfer"], rel=0.05)


def test_an_empty_shape_gets_the_worst_scores():
    empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    s = shape_error(box(0.3), empty)
    assert s["fscore_5pct"] == 0 and s["normal_error_deg"] == 180
    assert edge_gap(sharp_edge_points(box(0.3), 10), empty) == 1


def test_sharp_edges_of_a_box():
    points = sharp_edge_points(box(0.3), 400)
    on_a_side = (points.abs() - 0.3).abs() < 1e-6
    assert (on_a_side.sum(dim=1) >= 2).all(), "a point on an edge lies on two sides"
    assert len(points[(points[:, 0].abs() < 0.29)]) > 100, "all directions must appear"


def test_round_objects_have_no_sharp_edges():
    ball = grid_to_mesh(cell_centers(48).norm(dim=-1) - 0.4)
    assert len(sharp_edge_points(ball, 10)) == 0


def test_edge_gap_of_a_rounded_corner():
    # A box whose edges are rounded with radius r stays r * (sqrt(2) - 1) behind its edges.
    r, h = 0.1, 0.3
    q = cell_centers(96).abs() - (h - r)
    rounded = grid_to_mesh(q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0) - r)
    points = sharp_edge_points(box(h), 600)
    middle = points[(points.abs() < h - r).any(dim=1)]  # away from the corners of the box
    assert edge_gap(middle, rounded) == pytest.approx(r * (math.sqrt(2) - 1), rel=0.05)
    assert edge_gap(points, box(h)) < 1e-6


# ---------------------------------------------------------------------------------- sets


def slow_variety(new, real):
    """The same answer with plain loops."""
    pile, n = list(new) + list(real), len(new)
    alike = [[overlap_matrix(a[None], b[None]).item() for b in pile] for a in pile]
    covered, same = [0.0] * len(real), []
    for i, row in enumerate(alike):
        others = [(v, -j) for j, v in enumerate(row) if j != i]
        same.append(float((-max(others)[1] < n) == (i < n)))
        if i < n:
            covered[-max((v, -j) for j, v in enumerate(row[n:]))[1]] = 1.0
    return covered, same


def test_variety_against_loops():
    new, real = (furniture_grids(random_furniture(9, seed), 16) for seed in (1, 2))
    covered, same = variety(new, real)
    slow_covered, slow_same = slow_variety(new, real)
    assert covered.tolist() == slow_covered and same.tolist() == slow_same


def test_variety_of_known_sets():
    real = furniture_grids(random_furniture(48, 1), 24)
    one = furniture_grids(random_furniture(1, 4), 24).expand(48, -1, -1, -1)
    covered, same = variety(one, real)
    assert covered.sum() == 1 and same.mean() > 0.9
    covered, same = variety(furniture_grids(random_furniture(48, 7), 24), real)
    assert covered.mean() > 0.35 and 0.3 < same.mean() < 0.75


def test_copies_are_found():
    training, real, fresh = (furniture_grids(random_furniture(n, s), 32) for n, s in
                             ((60, 0), (20, 1), (20, 7)))  # fmt: skip
    ours = copying(training[5:25], training, real)
    assert ours["copies"] == 1 and ours["which"].tolist() == list(range(5, 25))
    assert ours["copies_of_real"] < 0.5
    assert copying(fresh, training, real)["copies"] < 0.5


# ---------------------------------------------------------------------------------- photos


@pytest.mark.parametrize("turn, tilt", [(30, 20), (-75, 10), (150, 30)])
def test_outline_agrees_with_the_renderer(turn, tilt):
    toys = random_furniture(4, 1)
    grids = furniture_grids(toys, 64)

    def grow(picture):
        """One more pixel on each side."""
        return torch.nn.functional.max_pool2d(picture[None, None].float(), 3, 1, 1)[0, 0] > 0

    for i in range(4):
        drawn = render(furniture_mesh(toys, i), 160, turn=turn, tilt=tilt)
        picture = torch.where(drawn["mask"], 255, 128).byte().expand(3, -1, -1)
        theirs, ours = photo_outline(picture), outlines(grids[i], [(turn, tilt)])[0]
        assert (ours & theirs).sum() / (ours | theirs).sum() > 0.75, f"object {i}"
        # What differs lies next to the other outline, except in a few narrow gaps.
        far = (ours & ~grow(theirs)) | (theirs & ~grow(ours))
        assert far.sum() <= 0.04 * theirs.sum(), f"object {i}: {far.sum()} of {theirs.sum()}"


def test_outline_of_nothing():
    grey = torch.full((3, 64, 64), 128, dtype=torch.uint8)
    assert not photo_outline(grey).any()
    score, ours = outline_match(torch.ones(8, 8, 8), grey)
    assert score == 0 and ours.shape == (SIZE, SIZE)


# ---------------------------------------------------------------------------------- files


def test_health_of_known_files(tmp_path):
    good = health(write_mesh(tmp_path / "l.glb", l_shape_mesh()))
    assert good["valid"] and good["closed"] and good["pieces"] == 1 and good["crumbs"] == 0
    cut = l_shape_mesh()
    cut.faces = cut.faces[1:]
    assert not health(write_mesh(tmp_path / "cut.glb", cut))["closed"]
    (tmp_path / "bad.glb").write_bytes(b"this is not a mesh")
    assert not health(tmp_path / "bad.glb")["valid"]


def test_a_crumb_is_counted(tmp_path):
    c = cell_centers(48)
    ball, crumb = c.norm(dim=-1) - 0.35, (c - 0.42).norm(dim=-1) - 0.035
    facts = health(write_mesh(tmp_path / "c.glb", grid_to_mesh(torch.minimum(ball, crumb))))
    assert facts["pieces"] == 2 and facts["crumbs"] == 1 and facts["closed"]


# ---------------------------------------------------------------------------------- differences


@pytest.mark.parametrize("pairs", [True, False])
def test_equal_models_rarely_differ(pairs):
    random, alarms = seeded(3), 0
    for _ in range(300):
        a, b = torch.randn(2, 40, generator=random)
        alarms += difference(a, b, pairs)["real"]
    assert alarms / 300 < 0.09  # 5% is the goal, and 300 tests are not exact


def test_range_agrees_with_the_textbook():
    a, b = torch.randn(2, 400, generator=seeded(4)).double()
    d = difference(a, b + 1, pairs=False)
    error = math.sqrt(a.var() / 400 + b.var() / 400)
    assert d["difference"] == pytest.approx((b + 1 - a).mean().item())
    assert d["high"] - d["low"] == pytest.approx(2 * 1.96 * error, rel=0.08)
    assert d["real"]


def test_a_race_is_fair_and_skips_the_first_turn(monkeypatch):
    """A pretend clock times two pretend models. One is slow only in the first turn."""
    order, clock = [], SimpleNamespace(now=0.0)
    pretend = SimpleNamespace(perf_counter=lambda: clock.now)
    monkeypatch.setattr("flow3d.eval.compare.time", pretend)

    class Runner:
        def __init__(self, name, walk, unpack, first=0.0):
            self.name, self.walk, self.rest, self.first = name, walk, unpack, first

        def new_latent(self, seed, count):
            order.append(self.name)
            clock.now += self.walk + self.first
            self.first = 0
            return Latent(torch.zeros(count, 1, 1))

        def unpack(self, latent):
            clock.now += self.rest

    # One round that counts: the middle value of more rounds would hide a slow first turn.
    slow, fast = race([Runner("a", 4.0, 2.0), Runner("b", 1.0, 2.0, first=50.0)], 2, rounds=1)
    assert order == ["a", "b"] * 2
    assert slow == pytest.approx((2.0, 3.0)) and fast == pytest.approx((0.5, 1.5))  # per shape


def test_verdicts_know_which_direction_is_good():
    random = seeded(1)
    a = {name: 0.5 + 0.05 * torch.randn(50, generator=random)
         for name in ("rebuilt fscore_2pct", "rebuilt edge_gap", "one piece")}  # fmt: skip
    b = {"rebuilt fscore_2pct": a["rebuilt fscore_2pct"] + 0.1,
         "rebuilt edge_gap": a["rebuilt edge_gap"] + 0.1, "one piece": a["one piece"]}  # fmt: skip
    rows = compare_scores(a, b)
    assert [r["verdict"] for r in rows] == ["better", "worse", "no real difference"]
    assert "no real difference" in as_table(rows)
