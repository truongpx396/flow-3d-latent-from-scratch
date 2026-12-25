"""flow3d train: train one stage from a settings file."""

import argparse
from pathlib import Path

from flow3d.cli.common import add_run_options, show, train


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument(
        "stage",
        choices=(
            "autoencoder",
            "structure_autoencoder",
            "structure_generator",
            "material_generator",
            "generator",
        ),
        metavar="{autoencoder,generator}",
        help="autoencoder stops after the first half; generator trains what is missing and "
        "reports. Two-stage models can also stop after structure_autoencoder or "
        "structure_generator",
    )
    parser.add_argument("--config", type=Path, metavar="FILE", help="a settings file")
    add_run_options(parser)


def run(args: argparse.Namespace) -> int:
    """Train, then print the main numbers."""
    args.changes.append(f"train.stage={args.stage}")
    show(train(args, args.config, "custom"))
    return 0
