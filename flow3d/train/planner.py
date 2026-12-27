# GENERATED from chapters/ch20_scaling/main.py: edit the chapter, not this file.
"""Library code from chapters/ch20_scaling. Its page explains every line."""

import math
from dataclasses import dataclass

BACKWARD = 3  # a training step costs about as much as three forward passes


def operations(width: int, layers: int, tokens: int, other: int = 0, other_width: int = 0) -> float:
    """Operations to send one shape through a transformer once. other: tokens of a photo."""
    look = 8 * tokens * width**2 + 4 * tokens**2 * width
    think = 16 * tokens * width**2
    photo = 4 * tokens * width**2 + 4 * other * other_width * width + 4 * tokens * other * width
    return layers * (look + think + (photo if other else 0))


def measured_speed(
    width: int, layers: int, tokens: int = 64, batch: int = 32, device="cpu"
) -> tuple[float, float]:
    """Seconds for one training step on this computer, and operations per second."""
    import torch

    from flow3d.nn.set_transformer import SetTransformer
    from flow3d.train.profile import seconds

    model = SetTransformer(8, width, layers, 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    x, t = torch.randn(batch, tokens, 8, device=device), torch.rand(batch, device=device)

    def step() -> None:
        """Forward, backward, and one move of the weights."""
        optimizer.zero_grad()
        model(x, t).square().mean().backward()
        optimizer.step()

    time = seconds(step, 5, device)
    return time, BACKWARD * batch * operations(width, layers, tokens) / time


@dataclass(frozen=True)
class Card:
    """A graphics card: its memory, its peak speed and a typical price."""

    name: str
    memory_gb: float
    peak: float  # operations per second with half precision (bf16)
    usd: float  # rent for one hour
    share: tuple[float, float] = (0.15, 0.45)  # of the peak that real training reaches


CARDS = [
    Card("RTX 3090", 24, 71e12, 0.25),
    Card("RTX 4090", 24, 165e12, 0.48),
    Card("RTX 5090", 32, 209e12, 0.72),
    Card("A100", 80, 312e12, 1.94),
    Card("H100", 80, 989e12, 3.92),
]


def training_hours(work: float, shapes: float, card: Card) -> tuple[float, float]:
    """The shortest and the longest time that we expect. work: operations for one shape."""
    fastest = BACKWARD * work * shapes / card.peak / 3600
    return fastest / card.share[1], fastest / card.share[0]


def predict(sizes: list[float], losses: list[float], size: float) -> float:
    """The loss at another size, from a straight line through the logarithms."""
    x, y = [math.log(s) for s in sizes], [math.log(v) for v in losses]
    middle_x, middle_y = sum(x) / len(x), sum(y) / len(y)
    spread = sum((a - middle_x) ** 2 for a in x)
    slope = sum((a - middle_x) * (b - middle_y) for a, b in zip(x, y, strict=True)) / spread
    return math.exp(middle_y + slope * (math.log(size) - middle_x))


def team_speed(workers: int, step_seconds: float, weights: float, gb_per_second: float) -> float:
    """How many times faster a team is than one worker. weights: how many numbers they exchange."""
    talk = 2 * (workers - 1) / workers * weights * 4 / 1e9 / gb_per_second
    return step_seconds / (step_seconds / workers + talk)


def weight_count(width: int, layers: int, other_width: int = 0) -> float:
    """About how many weights a transformer has. other_width: of the photo tokens."""
    photo = 2 * width**2 + 2 * other_width * width
    return layers * (18 * width**2 + (photo if other_width else 0))


def memory_gb(width: int, layers: int, tokens: int, batch: int, other_width: int = 0) -> float:
    """About how much memory a training needs with half precision."""
    kept = 25 * tokens * width * layers * batch * 2
    return (20 * weight_count(width, layers, other_width) + kept) / 1e9 + 1.5


SIZES = [(384, 6), (576, 8), (768, 12), (1024, 16), (1536, 24)]  # width and layers
TOKENS, PHOTO, PHOTO_WIDTH = 512, 65, 384  # as in the full-size photo model of chapter 11
BATCH, KEEP_BACK = 64, 0.3
FINE_TUNE_SHAPES = 20_000  # 200 objects, 100 times each
ENOUGH_TO_FINE_TUNE = 100  # objects


@dataclass
class Plan:
    """What to do with a budget, and why."""

    way: str  # "build", "fine-tune" or "use"
    why: str
    width: int = 0
    layers: int = 0
    objects: int = 0  # how many objects this needs
    accumulate: int = 1
    memory_gb: float = 0.0
    hours: tuple[float, float] = (0.0, 0.0)


def team_hours(work: float, shapes: float, card: Card, workers: int) -> tuple[float, float]:
    """Hours for a team. In the bad case, a fifth of the time is lost with talking."""
    low, high = training_hours(work, shapes, card)
    return low / workers, high / (workers if workers == 1 else 0.8 * workers)


def part_memory(width: int, layers: int, parts: int) -> float:
    """Memory for one part of the batch."""
    return memory_gb(width, layers, TOKENS, max(1, BATCH // parts), PHOTO_WIDTH)


def size_plan(width: int, layers: int, card: Card, workers: int) -> Plan:
    """What it takes to build a model of this size."""
    weights = weight_count(width, layers, PHOTO_WIDTH)
    objects = round(weights / 10_000)
    work = operations(width, layers, TOKENS, PHOTO, PHOTO_WIDTH)
    low, high = team_hours(1.5 * work, 1000 * objects, card, workers)  # half more: autoencoder
    parts = workers
    while parts < BATCH and part_memory(width, layers, parts) > 0.9 * card.memory_gb:
        parts *= 2
    memory = part_memory(width, layers, parts)
    return Plan("build", "", width, layers, objects, parts, memory, (low, high))


def plan(card: Card, hours: float, objects: int, goal: str = "narrow", workers: int = 1) -> Plan:
    """The best way for a budget of hours. goal: "narrow" (one kind of object) or "general"."""
    usable = (1 - KEEP_BACK) * hours
    if objects < ENOUGH_TO_FINE_TUNE:
        return Plan("use", f"{objects} objects are too few to teach a model anything")
    if goal == "narrow":
        fits = [
            p
            for p in (size_plan(w, n, card, workers) for w, n in SIZES)
            if p.objects <= objects
            and p.hours[1] <= usable
            and p.memory_gb <= 0.9 * card.memory_gb
        ]
        if fits:
            fits[-1].why = "the largest size that fits your data, your budget and your card"
            return fits[-1]
    tune = team_hours(operations(2048, 21, 2049, 257, 1024), FINE_TUNE_SHAPES, card, workers)
    if tune[1] <= usable and card.memory_gb >= 22:
        large = "all kinds of objects need a very large model, so start from a finished one"
        small = "your data or budget is too small for a model of your own"
        why = large if goal == "general" else small
        return Plan("fine-tune", why, objects=ENOUGH_TO_FINE_TUNE, hours=tune)
    return Plan("use", "the budget or the card is too small for a training")
