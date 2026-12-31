"""A first report: scores, pictures, and the nearest training shape beside every new shape."""

import statistics

from flow3d.core import metrics
from flow3d.core.pictures import BLUE, GREY, image_sheet, shade
from flow3d.core.report import write_report
from flow3d.core.stages import Reporter, register
from flow3d.core.surface import grid_to_mesh


@register("reporter", "simple")
class SimpleReporter(Reporter):
    """Scores the autoencoder and the generator separately. Chapter 18 builds the full version."""

    def __init__(self, settings):
        self.settings = settings

    def report(self, run) -> dict:
        """`run` is a finished `flow3d.core.pipeline.Pipeline`."""
        s, count = self.settings, self.settings.sample.count
        train, unseen = run.items("train"), run.items("test")
        test = unseen[slice(0, max(count, 8))].values

        rebuilt = run.rebuild(unseen[slice(0, min(count, len(unseen)))]).values
        pairs = [metrics.shape_scores(a, b) for a, b in zip(rebuilt, test, strict=False)]

        made, seconds = run.sample(s.run.seed, count)
        coarse = made.small()  # coarse grids are enough to find the most similar shape
        best, which = metrics.nearest_training_shape(coarse, train.small(device=run.device))
        nearest = train[which].values
        copies = [
            metrics.shape_scores(a, b)["fscore"] for a, b in zip(made.values, nearest, strict=True)
        ]
        covered = metrics.overlap_matrix(coarse, unseen.small()).argmax(dim=1).unique()
        share = len(covered) / min(count, len(unseen))

        meshes = [grid_to_mesh(g) for g in made.values]
        closed = [metrics.mesh_is_closed(m) for m in meshes]
        single = [metrics.pieces(g) == 1 for g in made.values]

        shown = min(8, count)
        rows = [
            (f"new shapes ({s.run.size})", shade(made.values[:shown], color=BLUE)),
            ("nearest training shapes", shade(nearest[:shown], color=GREY)),
            ("test shapes", shade(test[:shown], color=GREY)),
            ("rebuilt by the autoencoder", shade(rebuilt[:shown], color=BLUE)),
        ]
        image_sheet(rows, run.folder.path / "images" / "samples.png")

        average = metrics.average_with_range
        return write_report(
            run.folder,
            model=run.model_id,
            card=run.source.card,
            device=run.device,
            autoencoder={
                "fscore_2pct": average([p["fscore"] for p in pairs]),
                "chamfer": average([p["chamfer"] for p in pairs]),
                "normal_error_deg": average([p["normal_error_deg"] for p in pairs]),
                "objects": len(pairs),
            },
            generator={
                "samples": count,
                "coverage": {"mean": share, "low": share, "high": share},
                "nearest_train_fscore": average(copies),
            },
            mesh={
                "valid_file_rate": sum(len(m.faces) > 0 for m in meshes) / count,
                "clean_closed_rate": sum(closed) / count,
                "median_faces": int(statistics.median(len(m.faces) for m in meshes)),
            },
            speed={
                "seconds_per_asset": round(seconds / count, 4),
                "sampling_steps": s.sample.steps,
                "peak_memory_gb": run.peak_memory_gb(),
            },
            images=["images/samples.png"],
            notes=(
                f"Overlap with the nearest training shape: {best.mean():.2f} on average, "
                f"above 0.8 for {(best > 0.8).float().mean():.0%}. "
                f"In one piece: {sum(single) / count:.0%}. "
                "Coverage has no range, because it is measured once."
            ),
        )
