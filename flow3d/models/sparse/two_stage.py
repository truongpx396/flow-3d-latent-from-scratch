# GENERATED from chapters/ch14_two_stage/main.py: edit the chapter, not this file.
"""Library code from chapters/ch14_two_stage. Its page explains every line."""

import torch
from flow3d.models.sparse.detail_flow import DetailFlow
from flow3d.models.sparse.structure_autoencoder import StructureAutoencoder, cube_of
from flow3d.models.sparse.structure_flow import StructureFlow, yes_or_no

from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Generator, Latent, register

BLOCK = 8  # cells along each side of the block behind one token, as in chapter 13


def training_plan(
    rough: StructureAutoencoder, structure: StructureFlow, detail: DetailFlow
) -> list:
    """What to train, one after another: the name of the stage, the model and its loss."""

    def rough_loss(model, latent, seen):
        """Learn to rebuild the structures. The photo is not needed."""
        return model.loss(cube_of(latent, model.side))

    def structure_loss(model, latent, seen):
        """Learn to invent structure tokens. `rough` is finished by now, and stays as it is."""
        with torch.no_grad():
            tokens = rough.encode(cube_of(latent, rough.side))
        return model.loss(tokens, seen)

    def detail_loss(model, latent, seen):
        """Learn to invent shape tokens inside the true structure."""
        return model.loss(latent, seen)

    plan = [("structure_autoencoder", rough, rough_loss)]
    return [
        *plan,
        ("structure_generator", structure, structure_loss),
        ("generator", detail, detail_loss),
    ]


@register("generator", "two_stage")
class TwoStage(Generator):
    """First a rough structure, then the detail inside it."""

    def __init__(self, settings):
        super().__init__()
        s, a = settings.structure, settings.autoencoder
        if s.grid * BLOCK != settings.data.grid:
            raise SettingsError(f"structure.grid must be data.grid / {BLOCK}, not {s.grid}")
        self.rough = StructureAutoencoder(s.grid, s.latent_grid, a.latent_channels)
        self.structure, self.detail = StructureFlow(settings), DetailFlow(settings)

    def parts(self) -> list:
        """The pipeline trains these models one after another."""
        return training_plan(self.rough, self.structure, self.detail)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """The sum of all three losses, for a quick test. Real training uses `parts`."""
        return sum(measure(model, latent, condition) for _, model, measure in self.parts())

    @torch.no_grad()
    def sample_structure(self, condition, seed: int, count: int = 1) -> torch.Tensor:
        """Stage 1: which blocks are used, (count, side, side, side), True or False."""
        flow = self.structure
        noise = torch.randn(count, flow.count, flow.channels, generator=seeded(seed, 1))
        tokens = flow.sample(noise.to(flow.every.device), condition)
        return yes_or_no(self.rough.decode(tokens))

    def sample(self, condition, seed: int, count: int = 1) -> Latent:
        """Both stages. The structure stays in `middle`, so that you can look at it."""
        self.middle = self.sample_structure(condition, seed, count)
        return self.detail.sample(self.middle, seed, condition)
