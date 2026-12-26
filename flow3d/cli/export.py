"""flow3d export: new shapes of a finished run as files for other programs."""

import argparse
from pathlib import Path

from flow3d.cli.common import add_device
from flow3d.cli.sample import photo_condition
from flow3d.core.settings import SettingsError

DECODERS = {"glb": "clean_mesh", "ply": "splats"}


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--run", type=Path, required=True, metavar="DIR", help="a finished run")
    parser.add_argument(
        "--format", default="glb", choices=tuple(DECODERS), help="a mesh (glb) or splats (ply)"
    )
    parser.add_argument("--faces", type=int, metavar="N", help="triangles in the mesh")
    parser.add_argument("--texture", type=int, metavar="N", help="pixels per side of its pictures")
    parser.add_argument("--image", type=Path, metavar="FILE", help="a photo to follow")
    parser.add_argument("--seed", type=int, default=0, help="another seed gives other shapes")
    parser.add_argument("--count", type=int, default=1, help="how many shapes to export")
    parser.add_argument("--out", type=Path, metavar="FOLDER", help="where the files go")
    add_device(parser)


def make_decoder(pipeline, args: argparse.Namespace):
    """The decoder for this kind of file, with the wishes from the command line."""
    from flow3d.core.settings import check

    settings = pipeline.settings
    for name in ("faces", "texture"):
        if getattr(args, name) is not None:
            if args.format != "glb":
                raise SettingsError(f"--{name} is only for --format glb")
            setattr(settings.decoder, name, getattr(args, name))
    check(settings)
    return pipeline.trained_decoder(DECODERS[args.format])


def run(args: argparse.Namespace) -> int:
    """Write the files, and say what the export changed."""
    if args.count < 1:
        raise SettingsError("--count must be at least 1")
    if not (args.run / "state.json").exists():
        raise SettingsError(f"{args.run} is not a run folder: it has no state.json")
    if args.image is not None and not args.image.is_file():
        raise SettingsError(f"the photo {args.image} was not found")

    from flow3d.core.pipeline import open_run

    pipeline = open_run(args.run, args.device)
    decoder = make_decoder(pipeline, args)
    condition = None if args.image is None else photo_condition(pipeline, args.image)
    shapes, _ = pipeline.sample(args.seed, args.count, condition)
    folder = args.out or args.run / "exports"
    written = 0
    for i in range(args.count):
        path = folder / f"seed-{args.seed}-{i:02d}.{args.format}"
        try:
            decoder.export(shapes[i], path)
        except ValueError as problem:  # an empty shape: say so and go on with the others
            print(f"  shape {i:02d}: {problem}")
            continue
        written += 1
        print(f"  {path}  ({path.stat().st_size / 1e6:.2f} MB)")
        for name, value in decoder.facts.items():
            print(f"      {name}: {', '.join(value) or 'none' if name == 'repairs' else value}")
        if args.format == "glb" and decoder.facts["triangles before"] <= decoder.wanted:
            print(f"      The shape has fewer triangles than the {decoder.wanted:,} you allow.")
    print(f"{written} of {args.count} files written. Look at one with: flow3d view FILE")
    return 0 if written else 1
