# GENERATED from chapters/ch23_capstone/main.py: edit the chapter, not this file.
"""Library code from chapters/ch23_capstone. Its page explains every line."""

from flow3d.core.settings import Settings
from flow3d.train.planner import Card, operations, team_hours, weight_count

# Planned hours for each stage. Nobody has measured the baseline or the pro size yet.
PLANNED = {
    "baseline": {"S0": 0.25, "S1": 1, "S2": 5, "S3": 1, "S4": 6, "S5": 8, "S7": 0.75},
    "pro": {"S0": 0.1, "S1": 0.3, "S2": 1.5, "S3": 0.3, "S4": 1, "S5": 3, "S6": 1.3, "S7": 0.25},
}


USED_BLOCKS = 3007  # of 32 x 32 x 32, the average of 280 real pieces of furniture
PHOTO = {"dinov2-small": (65, 384), "dinov2-base": (65, 768)}  # tokens and their width


def photo_tokens(s: Settings) -> tuple[int, int]:
    """How many tokens a photo has, and how wide they are. Our own encoder fits its generator."""
    return PHOTO.get(s.condition.image_encoder.split(":")[1], (65, s.generator.width))


def networks(s: Settings) -> dict[str, tuple]:
    """For each generator of the recipe: width, layers, tokens, and how many shapes it sees."""
    t, pack = s.train, s.generator.pack
    blocks = round(USED_BLOCKS * (s.structure.grid / pack / 32) ** 2)  # a surface: the square
    size = (s.generator.width, s.generator.layers, blocks)
    seen = t.batch_size * t.accumulate
    rough = (s.structure.width, s.structure.layers, s.structure.latent_grid**3)
    often = (t.structure_steps or t.steps) * (t.structure_batch or t.batch_size) * t.accumulate
    parts = {"S4": (*rough, often), "S5": (*size, t.steps * seen)}
    if s.generator.name == "three_stage":
        parts["S6"] = (*size, (t.material_steps or t.steps) * seen)
    return parts


def generator_hours(s: Settings, card: Card, workers: int = 1) -> dict[str, tuple[float, float]]:
    """The shortest and the longest time that we expect for each generator."""
    photo, wide = photo_tokens(s)
    return {
        stage: team_hours(operations(width, layers, tokens, photo, wide), shapes, card, workers)
        for stage, (width, layers, tokens, shapes) in networks(s).items()
    }


def weights_of(s: Settings) -> dict[str, float]:
    """About how many weights each generator has."""
    wide = photo_tokens(s)[1]
    return {name: weight_count(w, n, wide) for name, (w, n, _, _) in networks(s).items()}
