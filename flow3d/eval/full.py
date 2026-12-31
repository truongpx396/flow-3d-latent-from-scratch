# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import statistics
import time
from dataclasses import dataclass, field

import torch

from flow3d.core.metrics import average_with_range, pieces
from flow3d.core.pictures import BLUE, GREY, image_sheet, shade
from flow3d.core.report import write_report
from flow3d.core.stages import Reporter, register
from flow3d.core.surface import grid_to_mesh
from flow3d.eval.copying import copying
from flow3d.eval.image_match import outline_match, photos_shown
from flow3d.eval.mesh_health import health
from flow3d.eval.shape import shape_error
from flow3d.eval.sharp import edge_gap, sharp_edge_points
from flow3d.eval.variety import variety


@dataclass
class Scores:
    """Everything we measured in one run."""

    values: dict[str, torch.Tensor] = field(default_factory=dict)  # one value for each object
    files: list[dict] = field(default_factory=list)  # the health of each exported file
    seconds: list[float] = field(default_factory=list)  # time for one shape, for each seed
    walking: list[float] = field(default_factory=list)  # the part of the generator in it
    facts: dict = field(default_factory=dict)  # copies, and which training shape is closest
    shapes: dict[str, torch.Tensor] = field(default_factory=dict)  # grids for the pictures


def score_autoencoder(run, count: int, scores: Scores) -> None:
    """Rebuild test objects and compare each with its original."""
    shapes, rows = run.items("test")[slice(0, count)], []
    rebuilt = run.rebuild(shapes).values
    for i, (old, new) in enumerate(zip(shapes.values, rebuilt, strict=True)):
        true, made = grid_to_mesh(old), grid_to_mesh(new)
        known = shapes.extra.get("sharp_points")
        edges = sharp_edge_points(true, 300) if known is None else known[i, :300]
        rows.append(shape_error(true, made) | {"edge_gap": edge_gap(edges, made)})
    scores.values |= {f"rebuilt {k}": torch.tensor([r[k] for r in rows]) for k in rows[0]}
    scores.shapes |= {"test": shapes.values, "rebuilt": rebuilt}


def fits_photos(made: torch.Tensor, real: torch.Tensor, photos: torch.Tensor) -> dict:
    """Compare each new shape with its photo, and with the true object in that photo."""
    pairs = list(zip(made, photos, real, strict=True))
    outline = [outline_match(new, photo)[0] for new, photo, _ in pairs]
    close = [shape_error(grid_to_mesh(r), grid_to_mesh(new))["fscore_2pct"] for new, _, r in pairs]
    return {"outline": torch.tensor(outline), "photo fscore": torch.tensor(close)}


def walking_time(run, count: int) -> float:
    """Seconds that the generator alone needs for one shape."""
    start = time.perf_counter()
    run.new_latent(0, count).tokens.sum().item()  # reading a number waits for the graphics card
    return (time.perf_counter() - start) / count


def score_generator(run, count: int, seeds: int, scores: Scores) -> None:
    """Make new shapes with several seeds. Compare them with real ones and with the photos."""
    unseen = run.items("test")[slice(0, count)]
    real, coarse = unseen.values, unseen.small()  # coarse grids are enough to compare many shapes
    training = run.items("train").small(device=run.device)
    photos, found = photos_shown(run, count), {}
    run.sample(0, 1)  # the first call is always slow, so it does not count
    for seed in range(seeds):
        made, seconds = run.sample(run.settings.run.seed + seed, count)
        scores.seconds.append(seconds / count)
        scores.walking.append(walking_time(run, count))
        new = made.small()
        covered, same_set = variety(new, coarse)
        copied = copying(new, training, coarse)
        whole = torch.tensor([float(pieces(g) == 1) for g in made.values])
        one = {"covered": covered, "same set": same_set, "one piece": whole}
        if photos is not None:
            one |= fits_photos(made.values, real, photos)
        for name, values in one.items():
            found.setdefault(name, []).append(values)
        if seed == 0:
            scores.shapes["new"], scores.facts = made.values, copied
            scores.files = check_files(run, made, count)
    scores.values |= {name: torch.stack(v).mean(dim=0) for name, v in found.items()}


def measure(run, count: int = 0, seeds: int = 1) -> Scores:
    """All scores of a finished run."""
    count = min(count or run.settings.sample.count, len(run.items("test")))
    scores = Scores()
    score_autoencoder(run, count, scores)
    score_generator(run, count, seeds, scores)
    return scores


def check_files(run, made, count: int) -> list[dict]:
    """Export every shape as a mesh file and look at the result."""
    folder, files = run.folder.path / "samples" / "checked", []
    for i in range(count):
        path = folder / f"{i:02d}{run.decoder.suffix}"
        try:
            run.decoder.export(made[i], path)
        except ValueError as problem:  # an empty shape
            files.append({"valid": False, "problem": str(problem)})
            continue
        splats = run.decoder.suffix != ".glb"  # splats have no triangles to check
        files.append({"valid": True} if splats else health(path))
    return files


def closest_fscore(run, s: Scores) -> dict:
    """The F-score of each new shape with the training shape that is most similar."""
    training = run.items("train")[s.facts["which"].cpu()].values
    pairs = zip(training, s.shapes["new"], strict=True)
    return average_with_range(
        [shape_error(grid_to_mesh(a), grid_to_mesh(b))["fscore_2pct"] for a, b in pairs]
    )


def limits(s: Scores) -> str:
    """The limits of these numbers, in words."""
    return (
        f"Overlap above 0.95 with a training shape: {s.facts['copies']:.0%} of the new shapes, "
        f"and {s.facts['copies_of_real']:.0%} of unseen real shapes. "
        "Real shapes reach a coverage of only about 50% and a nearest-neighbor accuracy near 50%. "
        "image_similarity is the overlap of outlines. Unrelated furniture reaches about 0.6."
    )


def draw(run, s: Scores) -> None:
    """New shapes, their closest training shapes, and originals with their rebuilt versions."""
    training = run.items("train")[s.facts["which"].cpu()].values
    rows = [("new shapes", s.shapes["new"], BLUE), ("closest training shapes", training, GREY),
            ("unseen shapes", s.shapes["test"], GREY),
            ("rebuilt by the autoencoder", s.shapes["rebuilt"], BLUE)]  # fmt: skip
    pictures = [(words, shade(grids[:8], color=color)) for words, grids, color in rows]
    image_sheet(pictures, run.folder.path / "images" / "report.png")


@register("reporter", "full")
class FullReporter(Reporter):
    """The complete report card: both halves, files, speed and plain pictures."""

    def __init__(self, settings):
        self.settings, self.scores = settings, None

    def report(self, run) -> dict:
        """Measure a finished run, and write its report card and its pictures."""
        s = self.scores = measure(run)
        v, files = {k: average_with_range(x) for k, x in s.values.items()}, s.files
        rebuilt = {"fscore_2pct": "fscore_2pct", "chamfer": "chamfer",
                   "normal_error_deg": "normal_error_deg", "sharp_edge_error": "edge_gap"}
        generator = {"samples": len(files), "coverage": v["covered"],
                     "nearest_neighbor_accuracy": v["same set"],
                     "nearest_train_fscore": closest_fscore(run, s)}  # fmt: skip
        if "outline" in v:
            generator |= {"image_similarity": v["outline"], "photo_fscore": v["photo fscore"]}
        draw(run, s)
        return write_report(
            run.folder, model=run.model_id, card=run.source.card, device=run.device,
            autoencoder={name: v[f"rebuilt {ours}"] for name, ours in rebuilt.items()}
            | {"objects": len(s.values["rebuilt chamfer"])},
            generator=generator,
            mesh={"valid_file_rate": sum(f["valid"] for f in files) / len(files),
                  "clean_closed_rate": sum(f.get("closed", False) for f in files) / len(files),
                  "one_piece_rate": v["one piece"]["mean"],
                  "median_faces": int(statistics.median(f.get("triangles", 0) for f in files))},
            speed={"seconds_per_asset": round(statistics.median(s.seconds), 4),
                   "generator_seconds": round(statistics.median(s.walking), 5),
                   "sampling_steps": self.settings.sample.steps,
                   "peak_memory_gb": run.peak_memory_gb()},
            images=["images/report.png"], notes=limits(s),
        )  # fmt: skip
