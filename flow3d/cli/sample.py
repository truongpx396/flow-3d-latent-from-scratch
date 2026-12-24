"""flow3d sample: make new shapes with a finished run."""

import argparse
from pathlib import Path

from flow3d.cli.common import add_device
from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--run", type=Path, required=True, metavar="DIR", help="a finished run")
    parser.add_argument("--image", type=Path, metavar="FILE", help="a photo to follow (chapter 11)")
    parser.add_argument("--seed", type=int, default=0, help="another seed gives other shapes")
    parser.add_argument("--count", type=int, default=4, help="how many shapes to make")
    add_device(parser)


def run(args: argparse.Namespace) -> int:
    """Write one mesh file per shape, and one picture of all of them."""
    if args.image is not None:
        raise SettingsError("making a shape from a photo arrives with chapter 11")
    if args.count < 1:
        raise SettingsError("--count must be at least 1")
    if not (args.run / "state.json").exists():
        raise SettingsError(f"{args.run} is not a run folder: it has no state.json")

    from flow3d.core.pictures import image_sheet, shade
    from flow3d.core.pipeline import open_run

    pipeline = open_run(args.run, args.device)
    shapes, seconds = pipeline.sample(args.seed, args.count)
    folder = args.run / "samples" / f"seed-{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        path = folder / f"shape-{i:02d}.glb"
        try:
            pipeline.decoder.export(shapes[i], path)
        except ValueError as problem:  # an empty shape: say so and go on with the others
            print(f"  shape {i:02d}: {problem}")
        else:
            print(f"  {path}")
    pictures = shade(shapes.values[:8])
    image_sheet([(f"seed {args.seed}", pictures)], folder / "shapes.png")
    print(f"  {folder / 'shapes.png'}")
    print(f"{args.count} shapes in {seconds:.1f} s. Look at one with: flow3d view FILE")
    return 0
