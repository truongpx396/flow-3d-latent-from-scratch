# GENERATED from chapters/ch15_materials/main.py: edit the chapter, not this file.
"""Library code from chapters/ch15_materials. Its page explains every line."""

import torch

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Latent, register
from flow3d.models.sparse.material_flow import MaterialFlow
from flow3d.models.sparse.two_stage import TwoStage


@register("generator", "three_stage")
class ThreeStage(TwoStage):
    """Structure, then detail, then materials."""

    def __init__(self, settings):
        if settings.autoencoder.name != "materials":
            raise SettingsError("generator 'three_stage' needs autoencoder.name = \"materials\"")
        super().__init__(settings)
        self.paint = MaterialFlow(settings)

    def parts(self) -> list:
        """The plan of the two-stage generator, with the materials before the last part."""
        *structure, (name, detail, detail_loss) = super().parts()
        channels = self.paint.channels

        def shape_loss(model, latent, seen):
            """The detail stage sees the first half of each token."""
            return detail_loss(model, latent.with_tokens(latent.tokens[..., :channels]), seen)

        def paint_loss(model, latent, seen):
            """The true shape is known, and the paint is asked for."""
            return model.loss(latent, seen)

        paint = ("material_generator", self.paint, paint_loss)
        return [*structure, paint, (name, detail, shape_loss)]

    def sample(self, condition, seed: int, count: int = 1) -> Latent:
        """A new shape first, and then the paint for it."""
        shape = super().sample(condition, seed, count)
        empty = torch.zeros_like(shape.tokens)
        both = shape.with_tokens(torch.cat([shape.tokens, empty], dim=-1))
        return self.paint.sample(both, seed, condition)
