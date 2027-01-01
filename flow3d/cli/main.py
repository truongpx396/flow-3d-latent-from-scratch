"""The `flow3d` command.

Exit codes: 0 worked, 1 failed while running, 2 wrong command or settings, 3 a check failed,
4 out of memory or disk.
"""

import argparse
import importlib
import sys
import urllib.error

from flow3d import __version__

# name -> (module, one line of help). A module is imported only when its command is used.
COMMANDS = {
    "doctor": ("flow3d.cli.doctor", "check this computer and suggest a track"),
    "train": ("flow3d.cli.train", "train one stage from a settings file"),
    "sample": ("flow3d.cli.sample", "make new shapes with a finished run"),
    "export": ("flow3d.cli.export", "write clean files for other 3D programs"),
    "view": ("flow3d.cli.view", "turn a 3D file into a page you can open and rotate"),
    "data": ("flow3d.cli.data", "clean 3D files, and say what was repaired or rejected"),
    "fetch": ("flow3d.cli.fetch", "download a checkpoint or data pack"),
    "milestone": ("flow3d.cli.milestone", "train a milestone model and make its gallery"),
    "eval": ("flow3d.cli.eval", "score a finished run, or compare two runs fairly"),
    "demo": ("flow3d.cli.demo", "open a page that turns a photo into a 3D file"),
    "bench": ("flow3d.cli.bench", "measure each way to train faster on this computer"),
    "plan": ("flow3d.cli.plan", "suggest a model size, a time and a cost for a budget"),
    "speedrun": ("flow3d.cli.speedrun", "run the whole project with one command"),
    "submit": ("flow3d.cli.submit", "check a report card and prepare a leaderboard entry"),
}

# Promised by the command contract, and built in a later chapter.
COMING: dict[str, int] = {}

MEMORY_FIXES = """Try these in order, and stop at the first one that works:
  1. Close other programs that use the same memory.
  2. Halve the batch:          train.batch_size=16
                               Add train.accumulate=2 to learn from as many shapes as before
  3. Recompute, do not store:  speed.grad_checkpointing=true (slower, same result)
  4. On a GPU, half precision: speed.precision=bf16 (fp16 on a card from before 2020)
  5. Use a smaller network:    generator.width=96
  6. Use a coarser grid:       data.grid=16 (the dense autoencoder needs latent_tokens=8 then)
Chapter 08 explains steps 2 to 4."""


class WrongCommand(Exception):
    """The command line cannot be understood."""


def build_parser() -> argparse.ArgumentParser:
    """The top-level parser, with one entry for every command."""
    parser = argparse.ArgumentParser(
        prog="flow3d", description="Build a photo-to-3D model from scratch."
    )
    parser.add_argument("--version", action="version", version=f"flow3d {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")
    for name, (module, text) in COMMANDS.items():
        sub = commands.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".")
        importlib.import_module(module).add_options(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in COMING:
        print(f"flow3d {argv[0]} arrives with chapter {COMING[argv[0]]:02d}.", file=sys.stderr)
        return 2
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:  # argparse has already printed its message
        return stop.code or 0
    if args.command is None:
        parser.print_help()
        return 2
    return guarded(importlib.import_module(COMMANDS[args.command][0]).run, args)


def guarded(run, args: argparse.Namespace) -> int:
    """Turn expected problems into a clear message and the right exit code."""
    from flow3d.core.settings import SettingsError

    try:
        return run(args) or 0
    except SettingsError as problem:
        return _say(problem, 2)
    except KeyboardInterrupt:
        return _say("stopped. Start the same command again with --continue to go on.", 1)
    except OSError as problem:
        if not isinstance(problem, urllib.error.URLError):
            raise
        return _say(f"the download failed: {problem}. Try again: it continues where it stopped.", 1)
    except MemoryError as problem:
        return _say(f"out of memory. {problem}\n{MEMORY_FIXES}", 4)
    except RuntimeError as problem:
        from flow3d.cli.fetch import WrongHash
        from flow3d.core.estimate import Declined, NotEnoughDisk
        from flow3d.core.fit import CannotLearn, TimeIsUp

        if isinstance(problem, Declined):
            return _say(problem, 2)
        if isinstance(problem, NotEnoughDisk):
            return _say(problem, 4)
        if isinstance(problem, CannotLearn | WrongHash):
            return _say(problem, 3)
        if isinstance(problem, TimeIsUp):
            return _say(problem, 1)
        if "out of memory" in str(problem).lower():
            return _say(f"out of memory.\n{MEMORY_FIXES}", 4)
        raise  # a real bug: the full traceback helps more than a short message


def _say(message, code: int) -> int:
    print(f"flow3d: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
