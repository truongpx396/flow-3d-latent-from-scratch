"""Structure and detail by hand, places, padding, and one object through both stages."""

from pathlib import Path

import pytest
import torch

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import GridField, Latent, build
from flow3d.models.sparse.shape_autoencoder import to_latent
from flow3d.models.sparse.structure_autoencoder import StructureAutoencoder, cube_of
from flow3d.models.sparse.structure_flow import yes_or_no
from flow3d.models.sparse.tensor import Sparse
from flow3d.simple.toy_furniture import furniture_grids, random_furniture
from flow3d.train.optim import Muon


def settings(**changes):
    """A tiny two-stage model for grids with 32 cells per side."""
    raw = {
        "run": {"name": "t", "size": "smoke", "seed": 0},
        "data": {"source": "toy_furniture", "grid": 32, "train_shapes": 8, "test_shapes": 4},
        "autoencoder": {"name": "sparse", "latent_channels": 8, "width": 32},
        "structure": {"grid": 4, "latent_grid": 2, "width": 48, "layers": 2, "heads": 4},
        "generator": {"name": "two_stage", "width": 48, "layers": 2, "heads": 4},
        "condition": {"image_encoder": "scratch:tiny"},
        "train": {"steps": 2, "autoencoder_steps": 2, "batch_size": 4, "overfit_first": False},
        "sample": {"steps": 5, "count": 2, "guidance": 2.0},
    }
    for path, value in changes.items():
        section, key = path.split("__")
        raw[section][key] = value
    return from_dict(raw)


def codes(count=3) -> Latent:
    """Real places of toy furniture, with random tokens."""
    s = settings()
    torch.manual_seed(0)
    coder = build("autoencoder", "sparse", s)
    with torch.no_grad():
        return coder.encode(GridField(furniture_grids(random_furniture(count, 0), 32)))


def awake(model):
    """New flow models end with zeros. Give them some opinions."""
    torch.manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            p += 0.02 * torch.randn_like(p)
    return model.eval()


def test_structure_then_detail_by_hand():
    """The letter C from "Work it out on paper": 16 answers, then 6 times 4 pixels."""
    structure = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]]).bool()
    detail = torch.ones(6, 4, dtype=torch.long)
    detail[1], detail[5] = torch.tensor([1, 1, 0, 1]), torch.tensor([0, 1, 1, 1])
    picture = torch.zeros(8, 8, dtype=torch.long)
    for (row, column), pixels in zip(structure.nonzero().tolist(), detail, strict=True):
        picture[2 * row : 2 * row + 2, 2 * column : 2 * column + 2] = pixels.view(2, 2)
    drawn = ["".join(".#"[p] for p in line) for line in picture.tolist()]
    assert drawn == ["..####..", "..##.#..", *["..##...."] * 4, "..##.#..", "..####.."]
    assert structure.numel() + detail.numel() == 40


def test_places_become_a_cube_and_back():
    latent = codes()
    cube = cube_of(latent, 4)
    assert cube.flatten(1).sum(1).tolist() == latent.mask.sum(1).tolist()
    cells = cube.nonzero()
    again = to_latent(Sparse(cells, torch.zeros(len(cells), 1), 4, len(cube)))
    assert torch.equal(again.coords, latent.coords) and torch.equal(again.mask, latent.mask)


def test_the_structure_autoencoder_learns_and_keeps_its_scale():
    cube = cube_of(codes(), 4)
    torch.manual_seed(0)
    model = StructureAutoencoder(4, 2, 8)
    tokens = model.encode(cube)
    assert tokens.shape == (3, 8, 8)
    assert torch.allclose(tokens.mean(-1), torch.zeros(3, 8), atol=1e-5)
    assert torch.allclose(tokens.std(-1, correction=0), torch.ones(3, 8), atol=1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        model.loss(cube).backward()
        optimizer.step()
    assert torch.equal(model.decode(model.encode(cube)) > 0, cube)
    with pytest.raises(SettingsError, match="structure.grid"):
        StructureAutoencoder(6, 4, 8)


def test_the_middle_result_can_be_viewed():
    model, photo = awake(build("generator", "two_stage", settings())), photos(2)
    latent = model.sample(photo, seed=3, count=2)
    assert model.middle.shape == (2, 4, 4, 4) and model.middle.dtype == torch.bool
    assert torch.equal(cube_of(latent, 4), model.middle), "detail stays inside the structure"
    assert torch.equal(model.sample_structure(photo, 3, 2), model.middle)


def photos(count: int) -> torch.Tensor:
    """Random photos as bytes."""
    source = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, (count, 3, 64, 64), generator=source).byte()


def test_dropped_cells_do_not_crash_the_detail():
    s = settings()
    model = awake(build("generator", "two_stage", s))
    coder = build("autoencoder", "sparse", s)
    structure = cube_of(codes(), 4)
    structure[0] &= torch.rand(4, 4, 4) < 0.3  # a damaged one
    structure[1] = False  # an empty one
    latent = model.detail.sample(structure, 0, photos(3))
    with torch.no_grad():
        shapes = coder.decode(latent).values
    assert shapes.shape == (3, 32, 32, 32) and shapes.isfinite().all()
    nothing = yes_or_no(-torch.rand(2, 4, 4, 4))
    assert nothing.flatten(1).sum(1).tolist() == [1, 1], "at least the best cell stays"


def test_the_filling_changes_nothing():
    """One object alone gives the same arrows as in a batch with longer ones."""
    model, latent = awake(build("generator", "two_stage", settings())).detail, codes()
    t, seen = torch.full((3,), 0.3), model.nothing.expand(3, -1, -1)
    with torch.no_grad():
        together = model.arrow(latent.tokens, t, latent.coords, latent.mask, seen)
        for i in range(3):
            many = int(latent.mask[i].sum())
            alone = (p[i : i + 1, :many] for p in (latent.tokens, latent.coords, latent.mask))
            x, cells, real = alone
            arrow = model.arrow(x, t[:1], cells, real, seen[:1])
            assert torch.allclose(arrow[0], together[i, :many], atol=1e-5)


def test_the_place_matters():
    model, latent = awake(build("generator", "two_stage", settings())).detail, codes(1)
    t, seen = torch.full((1,), 0.3), model.nothing
    with torch.no_grad():
        a = model.arrow(latent.tokens, t, latent.coords, latent.mask, seen)
        b = model.arrow(latent.tokens, t, latent.coords.flip(1), latent.mask, seen)
    assert (a - b).abs().max() > 1e-3


def test_wrong_sizes_give_a_clear_message():
    with pytest.raises(SettingsError, match="structure.grid must be data.grid / 8"):
        build("generator", "two_stage", settings(structure__grid=8))


def test_without_photos():
    s = settings(condition__image_encoder="none")
    model = awake(build("generator", "two_stage", s))
    assert model.loss(codes()).isfinite()
    assert len(model.sample(None, 0, 2)) == 2


def test_overfit_one_object_through_both_stages():
    """Both stages learn one object by heart. Then noise must become this object."""
    s, latent = settings(sample__steps=20), codes(1)
    model, photo = build("generator", "two_stage", s), photos(1)
    many = latent[torch.zeros(16, dtype=torch.long)]
    for _, part, measure in model.parts():
        optimizer = Muon(part.parameters(), lr=1e-2)
        for step in range(150):
            optimizer.param_groups[0]["lr"] = 1e-2 * (1 - 0.95 * step / 150)
            optimizer.zero_grad()
            measure(part, many, photo.expand(16, -1, -1, -1)).backward()
            optimizer.step()
        part.eval()
    made = model.sample(photo, seed=0, count=1)
    assert torch.equal(model.middle, cube_of(latent, 4)), "stage 1 knows the structure"
    error = (made.tokens - latent.tokens).square().mean() / latent.tokens.var()
    assert error < 0.1, "stage 2 knows the tokens"


def test_the_pipeline_trains_every_part_and_can_reuse_the_structure(tmp_path):
    """Stop after the structure, continue, and start a second run from this structure."""
    s = settings(train__stage="structure_generator")
    first = RunFolder.create(s, tmp_path)
    assert Pipeline(first, say=lambda _: None).run() is None
    assert first.state == "stopped" and first.finished("structure_generator")
    assert not first.finished("generator")

    second = settings(structure__from_run=str(first.path), autoencoder__from_run=str(first.path))
    folder = RunFolder.create(second, tmp_path)
    said = []
    report = Pipeline(folder, say=said.append).run()
    assert report is not None and any("structure: taken from" in line for line in said)
    for stage in ("structure_autoencoder", "structure_generator"):
        old, new = first.load(stage)[0], folder.load(stage)[0]
        assert all(torch.equal(old[k], new[k]) for k in new)
    other = settings(structure__from_run=str(first.path), structure__width=96)
    with pytest.raises(SettingsError, match="must be the same"):
        Pipeline(RunFolder.create(other, tmp_path), say=lambda _: None).run()


def test_full_settings_fit_together():
    from flow3d.core.settings import load

    s = load(Path(__file__).resolve().parents[1] / "configs/full.toml")
    assert s.structure.grid * 8 == s.data.grid
