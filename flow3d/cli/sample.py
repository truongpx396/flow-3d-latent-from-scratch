"""flow3d sample: make new shapes with a finished run."""

import argparse
from pathlib import Path

from flow3d.cli.common import add_device
from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--run", type=Path, required=True, metavar="DIR", help="a finished run")
    parser.add_argument(
        "--image", type=Path, metavar="FILE", help="a photo to follow, for models like milestone m3"
    )
    parser.add_argument("--seed", type=int, default=0, help="another seed gives other shapes")
    parser.add_argument("--count", type=int, default=4, help="how many shapes to make")
    add_device(parser)


def photo_condition(pipeline, image: Path):
    """Clean a photo, and turn it into what this model looks at."""
    if pipeline.settings.condition.image_encoder == "none":
        raise SettingsError(
            "this run was trained without photos, so it cannot follow one. "
            "Train one that can: flow3d milestone m3"
        )
    from flow3d.models.image_guidance import condition_from_file

    try:
        return condition_from_file(image, pipeline.settings, pipeline.device)
    except ValueError as problem:  # no object found, or a tool is missing
        raise SettingsError(f"{image}: {problem}") from problem


def painted_pictures(shapes):
    """Pictures (count, 128, 128, 3) of shapes with materials, or None when they have none."""
    import numpy as np
    import torch

    if shapes.materials(torch.zeros(len(shapes), 1, 3)) is None:
        return None
    from flow3d.core.surface import grid_to_mesh
    from flow3d.geometry.lighting import develop, take_photo  # built in chapter 15

    pictures = []
    for i in range(min(8, len(shapes))):
        one = shapes[i]
        mesh = grid_to_mesh(one.values[0])
        if len(mesh.faces):  # an empty shape has nothing to paint
            photo = take_photo(mesh, lambda p, one=one: one.materials(p[None])[0])
            pictures.append(develop(photo).numpy())
    return np.stack(pictures) if pictures else None


def run(args: argparse.Namespace) -> int:
    """Write one mesh file per shape, and one picture of all of them."""
    if args.count < 1:
        raise SettingsError("--count must be at least 1")
    if not (args.run / "state.json").exists():
        raise SettingsError(f"{args.run} is not a run folder: it has no state.json")
    if args.image is not None and not args.image.is_file():
        raise SettingsError(f"the photo {args.image} was not found")

    from flow3d.core.pictures import image_sheet, shade
    from flow3d.core.pipeline import open_run

    pipeline = open_run(args.run, args.device)
    condition, name = None, f"seed-{args.seed}"
    if args.image is not None:
        condition = photo_condition(pipeline, args.image)
        name = f"{args.image.stem}-seed-{args.seed}"
    shapes, seconds = pipeline.sample(args.seed, args.count, condition)
    folder = args.run / "samples" / name
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        path = folder / f"shape-{i:02d}{pipeline.decoder.suffix}"
        try:
            pipeline.decoder.export(shapes[i], path)
        except ValueError as problem:  # an empty shape: say so and go on with the others
            print(f"  shape {i:02d}: {problem}")
        else:
            print(f"  {path}")
    pictures = shade(shapes.values[:8])
    image_sheet([(f"seed {args.seed}", pictures)], folder / "shapes.png")
    print(f"  {folder / 'shapes.png'}")
    painted = painted_pictures(shapes)
    if painted is not None:
        image_sheet([("with materials, at noon", painted)], folder / "painted.png")
        print(f"  {folder / 'painted.png'}")
    if pipeline.generator.middle is not None:  # a two-stage model: show what the first stage made
        blocks = pipeline.generator.middle.cpu()[:8].float().mul(-2).add(1)
        blocks = blocks.repeat_interleave(4, 1).repeat_interleave(4, 2).repeat_interleave(4, 3)
        image_sheet([("rough structure", shade(blocks / blocks.shape[-1]))], folder / "rough.png")
        print(f"  {folder / 'rough.png'}")
    print(f"{args.count} shapes in {seconds:.1f} s. Look at one with: flow3d view FILE")
    return 0
