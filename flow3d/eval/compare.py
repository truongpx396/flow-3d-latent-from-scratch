# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import statistics
import time

import torch

from flow3d.core.device import seeded


def difference(a: torch.Tensor, b: torch.Tensor, pairs: bool, chance: float = 0.05) -> dict:
    """The average of b minus the average of a, with a range.

    a, b: one value for each object. With `pairs`, both lists belong to the same objects.
    chance: how often we accept a wrong alarm when both models are equal.
    """
    a, b, random = a.double(), b.double(), seeded(0, 95)

    def redraw(x: torch.Tensor) -> torch.Tensor:
        """4,000 averages of values that are drawn from x with repeats."""
        picks = torch.randint(0, len(x), (4000, len(x)), generator=random)
        average = x.mean()  # few objects make the range too small, so we widen it a little
        return average + (x[picks].mean(dim=1) - average) * (len(x) / max(1, len(x) - 1)) ** 0.5

    many = redraw(b - a) if pairs else redraw(b) - redraw(a)
    low, high = many.quantile(chance / 2).item(), many.quantile(1 - chance / 2).item()
    return {"difference": (b.mean() - a.mean()).item(), "low": low, "high": high,
            "real": not low <= 0 <= high}  # fmt: skip


SCORES = {  # name: (words, is more better?, do both runs judge the same objects?)
    "rebuilt fscore_2pct": ("autoencoder: F-score at 2%", True, True),
    "rebuilt normal_error_deg": ("autoencoder: angle between surfaces", False, True),
    "rebuilt edge_gap": ("autoencoder: gap at sharp edges", False, True),
    "photo fscore": ("F-score with the object in the photo", True, True),
    "outline": ("outline match with the photo", True, True),
    "covered": ("coverage", True, True),
    "same set": ("nearest-neighbor accuracy", False, False),
    "one piece": ("shapes in one piece", True, False),
}


def compare_scores(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> list[dict]:
    """One row for each score that both runs have. `verdict` is about the second run."""
    names = [name for name in SCORES if name in a and name in b]
    rows = []
    for name in names:
        words, more, pairs = SCORES[name]
        d = difference(a[name], b[name], pairs, chance=0.05 / len(names))
        good = (d["difference"] > 0) == more
        verdict = ("better" if good else "worse") if d["real"] else "no real difference"
        first, second = a[name].mean().item(), b[name].mean().item()
        rows.append({"score": words, "first": first, "second": second, "verdict": verdict} | d)
    return rows


def as_table(rows: list[dict]) -> str:
    """The rows as text for a terminal."""
    lines = [f"{'':38}{'first':>8}{'second':>8}  {'range of the difference':<25}second run is"]
    for r in rows:
        span = f"{r['low']:+.3f} to {r['high']:+.3f}"
        numbers = f"{r['first']:8.3f}{r['second']:8.3f}"
        lines.append(f"{r['score']:38}{numbers}  {span:<25}{r['verdict']}")
    return "\n".join(lines)


def race(runs: list, count: int = 16, rounds: int = 7) -> list[tuple[float, float]]:
    """Seconds for one shape of each run: (generator alone, whole shape). They run in turns."""
    times = [([], []) for _ in runs]
    for turn in range(rounds + 1):
        for run, (walk, whole) in zip(runs, times, strict=True):
            start = time.perf_counter()
            latent = run.new_latent(turn, count)
            latent.tokens.sum().item()  # reading a number waits for the graphics card
            middle = time.perf_counter()
            run.unpack(latent)
            if turn:  # the first turn is always slower, so it does not count
                walk.append((middle - start) / count)
                whole.append((time.perf_counter() - start) / count)
    return [(statistics.median(walk), statistics.median(whole)) for walk, whole in times]
