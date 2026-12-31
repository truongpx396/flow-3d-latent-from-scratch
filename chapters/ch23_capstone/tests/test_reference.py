"""The budget on paper, packing against a plain transformer, resuming, and the reused parts."""

import json
import signal
from types import SimpleNamespace

import pytest
import torch

from flow3d.cli.speedrun import LIMITS, recipe
from flow3d.core.pipeline import Pipeline
from flow3d.core.report import check_report, reused_parts
from flow3d.core.runs import RunFolder, load_checkpoint
from flow3d.models.sparse.packing import PackedTransformer, packing_plan
from flow3d.models.sparse.shape_autoencoder import to_latent
from flow3d.models.sparse.tensor import from_dense
from flow3d.nn.positions import grid_positions
from flow3d.train.budget import PLANNED

FEW = ("train.steps=6", "train.autoencoder_steps=6", "train.batch_size=4", "sample.count=2",
       "train.overfit_first=false", "data.train_shapes=16", "data.test_shapes=8",
       "decoder.name=simple", "sample.steps=2")  # fmt: skip


def test_hand_worked_budget():
    """The numbers from "Work it out on paper"."""
    plan = PLANNED["baseline"]
    assert plan["S0"] + plan["S3"] == 1.25
    assert plan["S1"] + plan["S2"] == 6
    assert plan["S4"] + plan["S5"] == 14
    assert sum(plan.values()) == 22
    hours, usd = LIMITS["baseline"]
    assert hours - 22 == 2 and round(usd / hours, 2) == 2.08
    assert sum(PLANNED["pro"].values()) == pytest.approx(7.75)


def test_hand_worked_packing():
    """Five places in a flat world become two wide tokens."""
    places = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 2, 3], [0, 3, 3]])
    _, wide, seat, count = packing_plan(places[None], torch.ones(1, 5, dtype=torch.bool), 4)
    assert wide.tolist() == [0, 0, 0, 1, 1] and seat.tolist() == [0, 1, 3, 1, 3] and count == 2


@pytest.fixture
def three_objects():
    """Three objects with very different numbers of tokens, and a packed network."""
    torch.manual_seed(0)
    used = torch.rand(3, 8, 8, 8) < torch.tensor([0.02, 0.1, 0.3])[:, None, None, None]
    latent = to_latent(from_dense(torch.randn(3, 5, 8, 8, 8), used))
    model = PackedTransformer(5, SimpleNamespace(width=48, layers=2, heads=4), 8)
    with torch.no_grad():  # a new network answers only zeros, which would prove nothing
        for weights in model.parameters():
            weights += 0.05 * torch.randn_like(weights)
    return latent, model


def test_every_token_has_its_own_seat(three_objects):
    latent, _ = three_objects
    owner, wide, seat, count = packing_plan(latent.coords, latent.mask, 8)
    seats = set(zip(owner.tolist(), wide.tolist(), seat.tolist(), strict=True))
    assert len(seats) == len(owner) == latent.mask.sum()
    cubes = [{tuple(c) for c in (cells[real] // 2).tolist()}
             for cells, real in zip(latent.coords, latent.mask, strict=True)]  # fmt: skip
    assert count == max(len(c) for c in cubes)


def test_packing_against_a_transformer_that_we_pack_by_hand(three_objects):
    """One object at a time, with ordinary loops and no padding."""
    latent, model = three_objects
    t = torch.rand(3)
    out = model(latent.tokens, t, None, latent.mask, latent.coords.float())
    waves = grid_positions(4, 48)
    for i in range(3):
        cells = latent.coords[i][latent.mask[i]].long().tolist()
        cubes = sorted({tuple(v // 2 for v in cell) for cell in cells})
        wide = torch.zeros(1, len(cubes), 8, 6)
        for value, cell in zip(latent.tokens[i][latent.mask[i]], cells, strict=True):
            a, b, c = (v % 2 for v in cell)
            row = cubes.index(tuple(v // 2 for v in cell))
            wide[0, row, 4 * a + 2 * b + c] = torch.cat([value, torch.ones(1)])
        place = torch.stack([waves[(a * 4 + b) * 4 + c] for a, b, c in cubes])[None]
        answer = model.net(wide.flatten(2), t[i : i + 1], None, None, place).view(-1, 8, 6)
        for n, cell in enumerate(cells):
            a, b, c = (v % 2 for v in cell)
            row = cubes.index(tuple(v // 2 for v in cell))
            assert torch.allclose(out[i, n], answer[row, 4 * a + 2 * b + c, :5], atol=1e-5)
        assert out[i, len(cells) :].abs().sum() == 0


@pytest.mark.parametrize("pack", [1, 2])
def test_a_stopped_run_matches_an_unbroken_one(pack, tmp_path, monkeypatch):
    """Stopped once in every network, and continued by a new program each time."""
    s = recipe("smoke", changes=(*FEW, f"generator.pack={pack}"))
    whole = RunFolder.create(s, tmp_path / "whole")
    report = Pipeline(whole, "cpu", say=lambda text: None).run()
    check_report(report)
    # A background program ignores Ctrl+C, so listen to it again for this test.
    monkeypatch.setattr(signal, "getsignal", lambda number: signal.default_int_handler)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    broken, stops = RunFolder.create(s, tmp_path / "broken"), []

    def stop_once(text: str) -> None:
        name, _, rest = text.strip().partition(": step 3/")
        if rest and name not in stops:
            stops.append(name)
            signal.raise_signal(signal.SIGINT)

    try:
        for _ in range(5):
            try:
                Pipeline(RunFolder(broken.path), "cpu", say=stop_once).run()
            except KeyboardInterrupt:
                continue
    finally:
        signal.signal(signal.SIGINT, before)
    names = ["autoencoder", "structure_autoencoder", "structure_generator", "generator"]
    assert stops == names and RunFolder(broken.path).state == "done"
    for stage in names:
        one, two = (load_checkpoint(run.checkpoint(stage))[0] for run in (whole, broken))
        assert all(torch.equal(one[key], two[key]) for key in one), stage
    again = json.loads((broken.path / "report.json").read_text(encoding="utf-8"))
    for part in ("autoencoder", "generator", "mesh", "settings_sha256"):
        assert again[part] == report[part]


def test_only_the_photo_encoder_is_reused():
    """The background remover is the second allowed part. It cleans photos, and no run trains it."""
    for size, wanted in (("smoke", []), ("baseline", ["image_encoder"]),
                         ("pro", ["image_encoder_base"])):  # fmt: skip
        parts = reused_parts(recipe(size))
        assert [part["id"] for part in parts] == wanted
        assert all(part["license"] == "Apache-2.0" for part in parts)
        assert reused_parts(recipe(size, scratch=True)) == []
