"""flow3d eval: a full report for one run, or a fair comparison of two runs."""

import argparse
import csv
import json
from pathlib import Path

from flow3d.cli.common import add_device
from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--run", type=Path, required=True, metavar="DIR", help="a finished run")
    parser.add_argument(
        "--compare",
        type=Path,
        metavar="DIR",
        help='an older run, or "base" for the model before its fine-tuning',
    )
    parser.add_argument("--count", type=int, default=32, help="objects for a comparison")
    parser.add_argument("--seeds", type=int, default=3, help="tries for each object")
    parser.add_argument(
        "--people", type=int, metavar="N", help="also write a test page with N questions"
    )
    add_device(parser)


def finished(path: Path, device: str):
    """Open a run, or say what is wrong with the folder."""
    from flow3d.core.pipeline import open_run

    if not (path / "state.json").exists():
        raise SettingsError(f"{path} is not a run folder: it has no state.json")
    return open_run(path, device)


def people_test(pipeline, count: int) -> Path:
    """Write the four-photo test with new shapes of this run. Returns the page."""
    from PIL import Image

    from flow3d.core.human_test import make_page, read_items
    from flow3d.core.pictures import shade
    from flow3d.core.stages import kinds_of
    from flow3d.eval.image_match import photos_shown

    photos = photos_shown(pipeline, min(len(pipeline.items("test")), max(64, 4 * count)))
    if photos is None:
        raise SettingsError("--people needs a model that follows photos, such as milestone m3")
    groups = kinds_of(pipeline.source, "test") or ["object"] * len(photos)
    seen, renders = pipeline.photos("test")[:, 0], []
    for start in range(0, len(photos), 16):  # a few at once: large shapes need much memory
        some = seen[start : start + 16]
        shapes, _ = pipeline.sample(pipeline.settings.run.seed + start, len(some), some)
        renders += list(shade(shapes.small(128), 256))
    folder = pipeline.folder.path / "people"
    folder.mkdir(exist_ok=True)
    with open(folder / "items.csv", "w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["id", "group", "shape", "photo", "render"])
        for i in range(len(photos)):
            photo, render = f"photo-{i:03d}.png", f"shape-{i:03d}.png"
            Image.fromarray(photos[i].permute(1, 2, 0).numpy()).save(folder / photo)
            Image.fromarray(renders[i]).save(folder / render)
            rows.writerow([i, groups[i], i, photo, render])
    try:
        return make_page(read_items(folder / "items.csv"), folder, count)
    except ValueError as problem:
        raise SettingsError(f"--people {count}: {problem}") from problem


def compare(args: argparse.Namespace, new) -> None:
    """Print a table with a verdict for each score, and save it with a picture."""
    from flow3d.core.pictures import BLUE, GREY, image_sheet, shade
    from flow3d.eval.compare import as_table, compare_scores, race
    from flow3d.eval.full import measure

    if args.compare == Path("base") and new.settings.finetune is not None:
        old = finished(args.run, args.device)
        old.generator.strength = 0.0  # without its additions, it is the old model again
    else:
        old = finished(args.compare, args.device)
    if old.settings.data != new.settings.data or old.settings.run.seed != new.settings.run.seed:
        raise SettingsError("both runs need the same [data] and run.seed, or the test is unfair")
    a, b = (measure(run, args.count, args.seeds) for run in (old, new))
    rows = compare_scores(a.values, b.values)
    print(f"first:  {args.compare}\nsecond: {args.run}\n")
    print(as_table(rows))
    walking, seconds = zip(*race([old, new]), strict=True)
    print()
    for words, (first, second) in (("generator alone:", walking), ("whole shape:", seconds)):
        faster = f"{first / second:.1f} times as fast"
        print(f"{words:17}{first * 1000:8.1f} ms, then {second * 1000:.1f} ms ({faster})")
    pictures = [
        (f"first: {args.compare.name}", shade(a.shapes["new"][:8], color=GREY)),
        (f"second: {args.run.name}", shade(b.shapes["new"][:8], color=BLUE)),
    ]
    picture = image_sheet(pictures, args.run / "images" / "comparison.png")
    facts = {"first": args.compare.name, "second": args.run.name, "scores": rows,
             "seconds_per_asset": seconds, "generator_seconds": walking}  # fmt: skip
    path = args.run / "comparison.json"
    path.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nThe same seeds side by side: {picture}\nAll numbers: {path}")


def run(args: argparse.Namespace) -> int:
    """Compare two runs, or write the report of one."""
    if args.count < 8 or args.seeds < 1:
        raise SettingsError("--count must be at least 8, and --seeds at least 1")
    pipeline = finished(args.run, args.device)
    if args.people:
        print(f"Send this page to people: {people_test(pipeline, args.people)}")
        print("Keep key.json for yourself. Chapter 18 shows how to count the answers.")
        return 0
    if args.compare is not None:
        compare(args, pipeline)
        return 0
    from flow3d.cli.common import show
    from flow3d.core.report import save_report
    from flow3d.core.stages import build

    old = pipeline.folder.report()
    pipeline.model_id = old["model"]  # m1, m2, m3 or custom
    new = build("reporter", "full", pipeline.settings).report(pipeline)
    show(save_report(pipeline.folder, new | {"cost": old["cost"]}))  # scoring again costs nothing
    print(f"  report:   {args.run / 'report.json'}\n  pictures: {args.run / 'images/report.png'}")
    return 0
