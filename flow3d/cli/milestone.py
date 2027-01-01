"""flow3d milestone: train one of the milestone models, and make a gallery of its shapes."""

import argparse
from pathlib import Path

from flow3d.cli.common import add_run_options, show, train
from flow3d.core.settings import SettingsError

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {
    "m1": "chapters/ch00_first_shapes/configs/smoke.toml",
    "m2": "chapters/ch07_latent_generator/configs/smoke.toml",
    "m3": "chapters/ch11_image_to_3d/configs/smoke.toml",
}


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("name", choices=tuple(CONFIGS), help="which milestone model")
    add_run_options(parser)


def make_gallery(folder: Path, count: int = 4) -> list[Path]:
    """Save the first shapes of a finished run as files, each with a page to turn it."""
    from flow3d.cli.view import write_page
    from flow3d.core.pipeline import open_run

    pipeline = open_run(folder, "cpu")
    shapes, _ = pipeline.sample(pipeline.settings.run.seed, count)
    gallery, pages = folder / "gallery", []
    gallery.mkdir(exist_ok=True)
    for i in range(count):
        path = gallery / f"shape-{i:02d}{pipeline.decoder.suffix}"
        try:
            pipeline.decoder.export(shapes[i], path)
        except ValueError:  # an empty shape has nothing to show
            continue
        pages.append(write_page(path))
    return pages


def run(args: argparse.Namespace) -> int:
    """Train, report, and write the gallery."""
    config = ROOT / CONFIGS[args.name]
    if not config.exists():
        raise SettingsError(f"{CONFIGS[args.name]} was not found. Run this in the project folder.")
    report = train(args, config, args.name)
    if report is None:  # only the data was prepared
        return 0
    show(report)
    folder = (args.resume.parent if args.resume else args.runs) / report["run_id"]
    print("\nOpen these pages in a browser, and turn the shapes with the mouse:")
    for page in make_gallery(folder):
        print(f"  {page}")
    return 0
