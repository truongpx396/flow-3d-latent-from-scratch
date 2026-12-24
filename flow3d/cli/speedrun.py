"""flow3d speedrun: the whole project with one command, from shapes to report."""

import argparse
from pathlib import Path

from flow3d.cli.common import add_run_options, show, train
from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--size", default="smoke", choices=("smoke", "baseline", "pro"))
    parser.add_argument("--add", default="", metavar="PARTS", help="materials,splats (chapter 23)")
    parser.add_argument(
        "--from-scratch-encoder", action="store_true", help="no reused image encoder (chapter 23)"
    )
    add_run_options(parser)


def config_file(size: str) -> Path:
    """The settings of a size. They live in the repository, so that learners can read them."""
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        path = root / "speedrun" / "configs" / f"{size}.toml"
        if path.exists():
            return path
    raise SettingsError(
        f"speedrun/configs/{size}.toml was not found. Run this inside the project folder."
    )


def run(args: argparse.Namespace) -> int:
    """Train both halves, make shapes, write the report. Finished stages are skipped."""
    if args.size != "smoke" or args.add or args.from_scratch_encoder:
        raise SettingsError(
            "for now only `flow3d speedrun --size smoke` works. "
            "Chapter 23 adds the larger sizes and their options."
        )
    show(
        train(args, None if args.resume else config_file(args.size), "m4")
    )  # the speedrun is milestone 4
    return 0
