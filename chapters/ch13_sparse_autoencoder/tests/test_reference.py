"""A tiny brick by hand, bands against exact balls, and the autoencoder on one shape."""

import sys
from pathlib import Path

import pytest
import torch

from flow3d.core.conventions import Mesh, cell_centers, l_shape_mesh, signed_volume
from flow3d.core.metrics import overlap
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import GridField, build
from flow3d.data.bands import BandPack, save_band
from flow3d.geometry.points import sample_surface
from flow3d.models.sparse.band import BRICK, REACH, BandField, band_of, fill, from_bricks, to_bricks
from flow3d.models.sparse.dual_grid import from_dual_grid, to_dual_grid
from flow3d.models.sparse.ops import children, down
from flow3d.models.sparse.shape_autoencoder import from_latent
from flow3d.simple.toy_furniture import furniture_grids, random_furniture
from flow3d.train.optim import Muon

ROOT = Path(__file__).resolve().parents[3]


def settings(grid=32, **data):
    """A small model."""
    return from_dict(
        {
            "run": {"name": "t", "size": "smoke", "seed": 0},
            "data": {"source": "toy_furniture", "grid": grid} | data,
            "autoencoder": {"name": "sparse", "latent_channels": 8, "width": 32},
        }
    )


def model(grid=32):
    """An untrained model with fixed weights."""
    torch.manual_seed(0)
    return build("autoencoder", "sparse", settings(grid))


def balls(n: int, radii=(0.2, 0.35)) -> torch.Tensor:
    """Exact distances to balls."""
    return torch.stack([cell_centers(n).norm(dim=-1) - r for r in radii])


def test_hand_worked_example():
    """A brick of 2 x 2 cells becomes an average and two slopes, and comes back."""
    encode = torch.tensor([[1, 1, 1, 1], [-2, -2, 2, 2], [-2, 2, -2, 2]]) / 4
    decode = torch.tensor([[1, -0.5, -0.5], [1, -0.5, 0.5], [1, 0.5, -0.5], [1, 0.5, 0.5]])
    flat, corner = torch.tensor([-1.0, 1, 1, 3]), torch.tensor([-1.0, 1, 1, 1])
    assert (encode @ flat).tolist() == [1, 2, 2] and torch.equal(decode @ encode @ flat, flat)
    assert (encode @ corner).tolist() == [0.5, 1, 1]
    assert (decode @ encode @ corner).tolist() == [-0.5, 0.5, 0.5, 1.5]


def test_bricks_hold_the_right_cells():
    grid = torch.arange(16**3).view(1, 16, 16, 16).float()
    bricks = to_bricks(grid)
    assert torch.equal(bricks[0, 1, 2, 3].view(4, 4, 4), grid[0, 4:8, 8:12, 12:16])
    assert torch.equal(from_bricks(bricks), grid)


def test_band_distances_are_exact_for_balls():
    n = 32
    grids = balls(n)
    band = band_of(grids)
    assert len(band.counts()) == 2 and band.counts()[1] > band.counts()[0] > 0
    corner = torch.cartesian_prod(*[torch.arange(BRICK)] * 3)
    b, *_ = band.cells.T
    places = (band.cells[:, None, 1:] * BRICK + corner + 0.5) / n - 0.5
    exact = places.norm(dim=-1) - torch.tensor([0.2, 0.35])[b][:, None]
    assert torch.allclose(band.values, (exact * n / REACH).clamp(-1, 1), atol=1e-5)
    # Every pair of neighboring cells with different signs lies inside the band.
    inside = torch.zeros(2, n, n, n, dtype=torch.bool)
    keep = torch.zeros(2, n // BRICK, n // BRICK, n // BRICK, dtype=torch.bool)
    keep[tuple(band.cells.T)] = True
    inside = from_bricks(keep[..., None].expand(-1, -1, -1, -1, 64))
    for axis in (1, 2, 3):
        a, c = grids.narrow(axis, 0, n - 1), grids.narrow(axis, 1, n - 1)
        both = inside.narrow(axis, 0, n - 1) & inside.narrow(axis, 1, n - 1)
        assert both[(a < 0) != (c < 0)].all()


@pytest.mark.parametrize("n", [32, 64])
def test_filling_finds_the_right_side(n):
    grids = torch.cat([balls(n, (0.45,)), furniture_grids(random_furniture(12, 3), n)])
    again = fill(band_of(grids))
    assert torch.equal(again < 0, grids < 0)
    near = grids.abs() < 1 / n
    assert torch.allclose(again[near], grids[near], atol=1e-5)


def test_a_field_can_be_split_and_repeated():
    grids = furniture_grids(random_furniture(4, 0), 32)
    field = BandField(band_of(grids), {"views": torch.arange(4)})
    some = field[torch.tensor([2, 0, 2])]
    assert len(some) == 3 and some.extra["views"].tolist() == [2, 0, 2]
    assert torch.equal(some.values, field.values[[2, 0, 2]])
    assert torch.equal(field[1].values, field.values[1:2]) and len(field[-2:]) == 2


def test_between_the_cells_a_band_knows_every_side_and_most_distances():
    """A point is exact when its eight corners are in the band. Its side is always right."""
    grids = furniture_grids(random_furniture(4, 0), 32)
    band = band_of(grids)
    points = torch.rand(4, 5000, 3, generator=torch.Generator().manual_seed(0)) - 0.5
    true, ours = GridField(grids).distance(points), BandField(band).distance(points)
    near = true.abs() < 1 / 32
    assert torch.equal(ours[near] < 0, true[near] < 0)
    stored = torch.zeros(4, 8, 8, 8, BRICK**3)
    stored[tuple(band.cells.T)] = 1.0
    known = near & (GridField(from_bricks(stored)).distance(points) > 0.999)
    assert known.sum() > 0.9 * near.sum()
    assert torch.allclose(ours[known], true[known], atol=1e-4)


def test_active_cells_match_the_input():
    grids = furniture_grids(random_furniture(3, 0), 32)
    band, m = band_of(grids), model()
    latent = m.encode(GridField(grids))
    codes = from_latent(latent, m.size)
    assert torch.equal(codes.cells, down(band).cells)
    assert latent.mask.sum(1).tolist() == down(band).counts().tolist()
    keep = children(codes, band)
    rebuilt, exists = m.decoder(codes, keep)
    assert torch.equal(rebuilt.cells, band.cells) and exists.shape == keep.shape


def test_padding_changes_nothing():
    grids, m = furniture_grids(random_furniture(3, 0), 32), model()
    together = m.encode(GridField(grids))
    for i in range(3):
        alone = m.encode(GridField(grids[i : i + 1]))
        real = together.mask[i]
        assert torch.equal(together.coords[i][real], alone.coords[0])
        assert torch.allclose(together.tokens[i][real], alone.tokens[0], atol=1e-5)


def test_grids_and_bands_give_the_same_codes():
    grids, m = furniture_grids(random_furniture(2, 0), 32), model()
    a, b = m.encode(GridField(grids)), m.encode(BandField(band_of(grids)))
    assert torch.equal(a.tokens, b.tokens) and torch.equal(a.coords, b.coords)


def test_a_decoder_that_drops_everything_does_not_crash():
    m = model()
    with torch.no_grad():
        m.decoder.exists[1].bias.fill_(-1000)
    out = m.decode(m.encode(GridField(balls(32))))
    assert out.values.shape == (2, 32, 32, 32) and out.values.isfinite().all()


def test_the_grid_must_fit():
    with pytest.raises(SettingsError, match="multiple of 8"):
        model(20)


def test_overfit_one_shape():
    """The model must be able to learn one chair by heart, with its own choice of children."""
    grid = GridField(furniture_grids(random_furniture(1, 5), 32))
    m = model()
    optimizer = Muon(m.parameters(), lr=1e-2)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 1e-2 * (1 - 0.95 * step / 300)
        optimizer.zero_grad()
        m.loss(grid).backward()
        optimizer.step()
    with torch.no_grad():
        rebuilt = m.decode(m.encode(grid)).values
    assert overlap(rebuilt, grid.values).item() > 0.95


def test_bands_of_a_pack(tmp_path):
    """The tool writes bands for a pack, and the shape source reads them."""
    from flow3d.data.pack import prepare

    sys.path.insert(0, str(ROOT / "tools/packs"))
    import add_bands

    prepare(ROOT / "data/samples", tmp_path, grid=32, views=0, pack=True)
    source = build("shape_source", "bands", settings(64, source="bands", pack=str(tmp_path)))
    assert isinstance(source, BandPack)
    with pytest.raises(SettingsError, match="add_bands"):
        source.items("train")
    assert add_bands.main([str(tmp_path), "--grid", "64", "--workers", "2"]) == 0
    shapes = source.items("train")
    assert len(shapes) > 0 and shapes.values.shape[1:] == (64, 64, 64)
    assert ((shapes.values < 0).flatten(1).sum(1) > 0).all(), "every object has an inside"
    codes = model(64).encode(shapes[slice(0, 2)])
    assert codes.tokens.isfinite().all()


def test_stored_bands_are_nearly_exact(tmp_path):
    band = band_of(balls(32, (0.3,)))
    save_band(tmp_path / "a.safetensors", band)
    from safetensors.torch import load_file

    part = load_file(str(tmp_path / "a.safetensors"))
    assert torch.equal(part["cells"].long(), band.cells[:, 1:])
    assert (part["values"] / 127 - band.values).abs().max() * REACH < 1 / 30


def test_dual_grid_keeps_a_closed_shape_closed():
    mesh = l_shape_mesh()
    again = from_dual_grid(to_dual_grid(mesh, 32))
    edges = torch.tensor(again.faces)[:, [0, 1, 1, 2, 2, 0]].view(-1, 2).sort(dim=1).values
    count = edges.unique(dim=0, return_counts=True)[1]
    assert (count % 2 == 0).all(), "a closed surface has no open edges"
    assert signed_volume(again) == pytest.approx(signed_volume(mesh), rel=0.05)
    assert signed_volume(again) > 0, "the triangles must look outward"


def test_dual_grid_keeps_an_open_sheet():
    corners = torch.tensor([[-0.4, 0.03, -0.4], [0.4, 0.03, -0.4], [0.4, 0.03, 0.4], [-0.4, 0.03, 0.4]])
    sheet = Mesh(corners.numpy(), torch.tensor([[0, 2, 1], [0, 3, 2]]).numpy())
    again = from_dual_grid(to_dual_grid(sheet, 16))
    assert len(again.faces) > 0
    assert again.vertices[:, 1] == pytest.approx(0.03, abs=1e-5)
    draw = torch.Generator().manual_seed(0)
    p, normal = sample_surface(again, 2000, draw)
    q, true_normal = sample_surface(sheet, 2000, draw)
    assert torch.cdist(q, p).amin(1).max() < 0.08, "the sheet has no holes"
    assert torch.allclose(normal, true_normal[:1].expand_as(normal), atol=1e-5)
