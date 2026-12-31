"""One recipe at three sizes: only settings differ, and the large sizes fit their plan."""

import pytest
import torch

from flow3d.cli import speedrun
from flow3d.core import stages
from flow3d.core.pipeline import Pipeline
from flow3d.core.settings import SettingsError
from flow3d.models.sparse.band import BandField, band_of
from flow3d.models.sparse.packing import pack_models
from flow3d.models.sparse.three_stage import ThreeStage
from flow3d.models.sparse.two_stage import TwoStage
from flow3d.train.budget import PLANNED, generator_hours, networks
from flow3d.train.planner import CARDS

SIZES = ("smoke", "baseline", "pro")
CARD = {card.name: card for card in CARDS}


def generator_on_paper(settings):
    """The generator without any numbers in it, so that even the pro size needs no memory."""
    with torch.device("meta"):
        model = ThreeStage(settings) if "three" in settings.generator.name else TwoStage(settings)
        if settings.generator.pack > 1:
            pack_models(model, settings)
    return model


def millions(model) -> float:
    return sum(w.numel() for w in model.parameters()) / 1e6


@pytest.mark.parametrize("size", SIZES)
def test_only_settings_differ(size):
    """The same shared file, the same kinds of stages, and no field that only one size knows."""
    path = speedrun.config_file(size)
    assert 'extends = "recipe.toml"' in path.read_text(encoding="utf-8")
    s = speedrun.recipe(size)
    assert s.run.size == size and s.run.name == f"speedrun-{size}"
    assert s.autoencoder.name in ("sparse", "materials")  # the second one only adds colors
    assert s.generator.name in ("two_stage", "three_stage")
    assert (s.decoder.name, s.reporter.name, s.optim.name) == ("clean_mesh", "full", "muon")
    assert s.structure.grid * 8 == s.data.grid
    assert len(s.data.categories) == 7


def test_the_baseline_is_shape_only_and_pro_has_materials():
    assert speedrun.recipe("baseline").generator.name == "two_stage"
    assert speedrun.recipe("pro").generator.name == "three_stage"
    assert speedrun.recipe("pro").data.source == "painted_bands"


@pytest.mark.parametrize(
    ("size", "weights"), [("smoke", (1, 1)), ("baseline", (68, 68)), ("pro", (68, 270))]
)
def test_weights(size, weights):
    model = generator_on_paper(speedrun.recipe(size))
    for flow, planned in zip((model.structure, model.detail), weights, strict=True):
        assert 0.5 * planned < millions(flow.net) < 1.5 * planned


@pytest.mark.parametrize(("size", "card", "workers"), [("baseline", "RTX 4090", 1),
                                                     ("pro", "H100", 8)])  # fmt: skip
def test_the_plan_is_inside_the_expected_time(size, card, workers):
    s, plan = speedrun.recipe(size), PLANNED[size]
    hours, usd = speedrun.LIMITS[size]
    assert sum(plan.values()) < hours
    assert sum(plan.values()) * workers * CARD[card].usd < usd
    expected = generator_hours(s, CARD[card], workers)
    for stage, (low, high) in expected.items():
        assert (low * high) ** 0.5 < plan[stage], stage  # the middle of a wide range
    slow = {stage: high for stage, (_, high) in expected.items()}
    assert sum((plan | slow).values()) < hours, "even the slow case must fit"


def test_packing_keeps_the_number_of_tokens():
    small, large = networks(speedrun.recipe("baseline")), networks(speedrun.recipe("pro"))
    assert (small["S4"][2], large["S4"][2]) == (512, 4096)  # the structure is not packed
    assert small["S5"][2] == large["S5"][2] == 3007


@pytest.mark.parametrize("size", SIZES)
def test_options(size):
    s = speedrun.recipe(size, ("materials", "splats"), scratch=True)
    assert s.autoencoder.name == "materials" and s.generator.name == "three_stage"
    assert s.data.source.startswith("painted_")
    assert s.condition.image_encoder == "scratch:tiny"
    added = ("-materials" if size != "pro" else "") + ("-scratch" if size != "smoke" else "")
    assert s.run.name == f"speedrun-{size}{added}"


def test_limits():
    """Time or money ends first, and hours that are used already count."""
    assert speedrun.limit_hours("baseline", 0.5) == 24
    assert speedrun.limit_hours("baseline", 5.0) == 10
    assert "24.0 h" in speedrun.check_limit("baseline", 4, 19, 0.5)
    with pytest.raises(SettingsError, match="--over-limit"):
        speedrun.check_limit("baseline", 6, 19, 0.5)
    with pytest.raises(SettingsError, match="--workers 8"):
        speedrun.check_limit("pro", 0, 9, None)


def test_table_moves_the_paint_to_its_own_stage():
    lines = speedrun.table({"autoencoder": 100.0, "material_generator": 50.0}, share=0.4)
    assert "60.0 min" in lines[2] and "S6" in lines[6] and "1.5 h" in lines[6]


# ------------------------------------------------------------------ a rehearsal with fine grids


@stages.register("shape_source", "fake_bands")
class FakeBands(stages.ShapeSource):
    """Balls and boxes with fine bands, where a real pack would be."""

    card = "fake-bands"

    def __init__(self, settings):
        self.grid, self.made = settings.data.grid, []

    def items(self, split):
        parts = []
        side = (torch.arange(self.grid) + 0.5) / self.grid - 0.5
        x, y, z = torch.meshgrid(side, side, side, indexing="ij")
        for i in range(8):
            r = 0.2 + 0.02 * i + (0.01 if split == "test" else 0)
            ball = (x**2 + y**2 + z**2).sqrt() - r
            box = torch.stack([x.abs() - r, y.abs() - r / 2, z.abs() - r]).amax(0)
            parts.append(band_of((ball if i % 2 else box)[None]))
        cells = torch.cat([torch.cat([torch.full_like(p.cells[:, :1], i), p.cells[:, 1:]], 1)
                           for i, p in enumerate(parts)])  # fmt: skip
        values = torch.cat([p.values for p in parts])
        self.made.append(BandField(type(parts[0]).of(cells, values, parts[0].size, 8)))
        return self.made[-1]


@pytest.mark.parametrize("pack", [1, 2])
def test_a_fine_run_never_builds_full_grids_of_all_shapes(pack, tmp_path):
    """With 256 cells per side, 20,000 full grids would need more than a terabyte."""
    from flow3d.core.runs import RunFolder

    s = speedrun.recipe("smoke", changes=(
        "data.source=fake_bands", "data.grid=128", "structure.grid=16", "structure.latent_grid=4",
        "condition.image_encoder=none", f"generator.pack={pack}", "generator.width=48",
        "generator.layers=1", "structure.width=48", "structure.layers=1", "autoencoder.width=16",
        "train.steps=2", "train.autoencoder_steps=2", "train.batch_size=2", "sample.steps=2",
        "sample.count=2", "train.overfit_first=false", "sample.guidance=1", "decoder.name=simple",
    ))  # fmt: skip
    pipeline = Pipeline(RunFolder.create(s, tmp_path), "cpu", say=lambda text: None)
    pipeline.estimate()
    report = pipeline.run()
    assert report["size"] == "smoke"
    assert pipeline.source.made and all(f._values is None for f in pipeline.source.made)
