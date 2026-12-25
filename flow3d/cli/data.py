"""flow3d data: clean 3D files, and report every repair and rejection."""

import argparse
from pathlib import Path

from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Options of this command."""
    parser.add_argument("source", type=Path, help="a mesh file, or a folder of them")
    parser.add_argument("--out", type=Path, default=Path("runs/data"), help="where results go")
    parser.add_argument("--grid", type=int, default=32, help="cells per side of the grids")
    parser.add_argument("--views", type=int, default=0, help="pictures of each shape in the pack")
    parser.add_argument(
        "--pack",
        action="store_true",
        help="also write a data pack for training; every file then needs a row in CREDITS.csv",
    )


def run(args: argparse.Namespace) -> int:
    """Clean, report, and return 3 when nothing could be used."""
    from flow3d.data.pack import ENDINGS, prepare

    if not args.source.exists():
        raise SettingsError(f"no such file or folder: {args.source}")
    if args.grid < 8 or args.views < 0:
        raise SettingsError("--grid must be at least 8, and --views cannot be negative")
    if args.source.is_file() and args.source.suffix.lower() not in ENDINGS:
        raise SettingsError(f"{args.source.name} is not one of {', '.join(ENDINGS)}")
    rows = prepare(args.source, args.out, args.grid, args.views, args.pack)
    if not rows:
        raise SettingsError(f"{args.source} holds no 3D files ({', '.join(ENDINGS)})")
    for row in rows:
        print(f"{row['id']}: {'kept' if row['kept'] else 'REJECTED: ' + row['reason']}")
        for repair in row["repairs"]:
            print(f"    {repair}")
    kept = sum(row["kept"] for row in rows)
    print(f"\n{kept} of {len(rows)} kept. Clean meshes and report.json are in {args.out}")
    if not args.pack and any(row["license"] == "unknown" for row in rows):
        print("Some licenses are unknown. Add them to CREDITS.csv before you train on these files.")
    return 0 if kept else 3
