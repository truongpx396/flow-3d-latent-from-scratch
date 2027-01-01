"""What every command shares: options, opening a run, and the question before a long run."""

import argparse
import copy
import re
import time
from collections.abc import Callable
from pathlib import Path

from flow3d.core.settings import Settings, SettingsError, check, load, parse_change

# These change how long a run may take, never what it learns. So a resumed run may change them.
SAFE_ON_RESUME = {"train.max_minutes", "train.save_every_minutes", "train.stage"}


def add_run_options(parser: argparse.ArgumentParser) -> None:
    """Options of every command that trains."""
    parser.add_argument("--resume", type=Path, metavar="DIR", help="continue a stopped run")
    parser.add_argument(
        "--continue",
        dest="go_on",
        action="store_true",
        help="continue the newest run with these settings, or start it when there is none",
    )
    parser.add_argument(
        "--stop-after",
        type=float,
        metavar="MINUTES",
        help="save and stop this session after so many minutes, for machines with a time limit",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="make the training shapes and photos, save them beside the runs, and stop. This "
        "needs no graphics card, and a later run in the same folder uses them",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="share the training between N graphics cards, or N programs with --device cpu",
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where run folders go")
    parser.add_argument("--yes", action="store_true", help="do not ask before a long run")
    add_device(parser)
    parser.add_argument(
        "changes",
        nargs="*",
        metavar="section.name=value",
        help="change a setting, for example train.batch_size=8",
    )


def add_device(parser: argparse.ArgumentParser) -> None:
    """The --device option."""
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))


def open_or_create(args: argparse.Namespace, config: Path | None):
    """The run folder to work in: a new one, or the one given with --resume."""
    from flow3d.core.runs import RunFolder

    if args.resume is None:
        if config is None:
            raise SettingsError("give a settings file with --config, or a run with --resume")
        settings = load(config, args.changes)
        return settings, lambda: RunFolder.create(settings, args.runs)
    if not (args.resume / "state.json").exists():
        raise SettingsError(f"{args.resume} is not a run folder: it has no state.json")
    folder = RunFolder(args.resume)
    change_safely(folder.settings, args.changes)
    if args.changes:
        folder.settings.save(folder.path / "settings.toml")
    return folder.settings, lambda: folder


def find_run(settings: Settings, root: Path) -> Path | None:
    """The newest run in a folder that was started with the same settings."""

    def meaning(s: Settings) -> str:
        """The fingerprint without the settings that a resumed run may change."""
        s = copy.deepcopy(s)
        for name in SAFE_ON_RESUME:
            section, field = name.split(".")
            setattr(getattr(s, section), field, getattr(getattr(Settings(), section), field))
        return s.sha256()

    pattern = re.compile(re.escape(settings.run.name) + r"(-\d+)?")
    folders = [
        p.parent for p in Path(root).glob("*/state.json") if pattern.fullmatch(p.parent.name)
    ]
    for path in sorted(folders, key=lambda p: (p / "state.json").stat().st_mtime, reverse=True):
        try:
            if meaning(load(path / "settings.toml")) == meaning(settings):
                return path
        except SettingsError:  # made by an older version of the project
            continue
    return None


def continue_or_start(args: argparse.Namespace, config: Path | None) -> None:
    """Fill in --resume when a matching run exists. Prints what it decided."""
    if args.resume is not None:
        raise SettingsError("use --continue or --resume, not both")
    if config is None:
        raise SettingsError("--continue needs a settings file, given with --config")
    settings = load(config, args.changes)
    args.resume = find_run(settings, args.runs)
    if args.resume is None:
        print(f"No earlier run with these settings in {args.runs}. Starting a new one.")
        return
    print(f"Continuing {args.resume}")
    safe = [n.split(".") for n in sorted(SAFE_ON_RESUME)]
    args.changes[:] = [f"{s}.{f}={getattr(getattr(settings, s), f)}" for s, f in safe]


def change_safely(settings: Settings, changes: list[str]) -> None:
    """Apply changes to a resumed run. Refuse any that would alter the result."""
    for text in changes:
        section, name, value = parse_change(text)
        if f"{section}.{name}" not in SAFE_ON_RESUME:
            raise SettingsError(
                f"{section}.{name} cannot change while resuming, because the result could no "
                f"longer be repeated. Start a new run, or change only {', '.join(SAFE_ON_RESUME)}."
            )
        wanted = type(getattr(getattr(settings, section), name))
        try:
            setattr(getattr(settings, section), name, wanted(value))
        except ValueError:
            raise SettingsError(f"{section}.{name} must be {wanted.__name__}") from None
    check(settings)


def train(
    args: argparse.Namespace,
    config: Path | None,
    model_id: str,
    look: Callable | None = None,
    also: str = "",
) -> dict | None:
    """Show what the run needs, ask if it is long, then train and report.

    look(pipeline, needs) may say more about the plan, refuse it, or set an earlier end.
    also: "splats" when the caller trains a splat decoder afterward.
    """
    import torch

    from flow3d.core.estimate import confirm
    from flow3d.core.pipeline import Pipeline
    from flow3d.core.team import check_team, run_together

    if args.stop_after is not None and args.stop_after <= 0:
        raise SettingsError("--stop-after must be more than 0 minutes")
    stop_at = None if args.stop_after is None else time.perf_counter() + args.stop_after * 60
    if args.go_on:
        continue_or_start(args, config)
    settings, make_folder = open_or_create(args, config)
    pipeline = Pipeline(settings, args.device, model_id)
    pipeline.stop_at, pipeline.runs = stop_at, args.resume.parent if args.resume else args.runs
    if args.prepare_only:
        prepare_only(pipeline)
        return None
    check_team(settings, args.workers, pipeline.device.type)
    if args.resume is not None:
        pipeline.folder = make_folder()
        if pipeline.folder.state == "done":
            print(f"{args.resume} is already finished. Its report is in {args.resume}/report.json")
            return pipeline.folder.report()
    print("Making training shapes, then timing a few steps. On a slow computer, "
          "this takes some minutes ...", flush=True)  # fmt: skip
    needs = pipeline.estimate(also) if also else pipeline.estimate()
    if args.workers > 1:
        needs.minutes /= args.workers
        needs.stages = {name: m / args.workers for name, m in needs.stages.items()}
        print(f"  {args.workers} workers: the time is the best case, the memory is for each one")
    if look is not None:
        look(pipeline, needs)
        stop_at = pipeline.stop_at
    confirm(needs, args.runs, args.yes)
    if pipeline.folder is None:  # only now, so that a declined run leaves nothing behind
        pipeline.folder = make_folder()
    print(f"Run folder: {pipeline.folder.path}")
    if args.workers == 1:
        return pipeline.run()
    left = None if stop_at is None else (stop_at - time.perf_counter()) / 60
    kind = pipeline.device.type
    path = pipeline.folder.path
    del pipeline  # its memory belongs to the workers now
    if kind == "cuda":
        torch.cuda.empty_cache()
    return run_together(path, kind, model_id, left, args.workers)


def prepare_only(pipeline) -> None:
    """Save the training data, so that a graphics card can start to train at once."""
    start, folder = time.perf_counter(), pipeline.prepare_data()
    if folder is None:
        print("Nothing to prepare: this data is made in seconds, or comes from files already.")
    else:
        size = sum(p.stat().st_size for p in folder.glob("*")) / 1e6
        print(f"Prepared in {time.perf_counter() - start:.0f} s: {folder} ({size:,.0f} MB)")
    print("Now start the same command without --prepare-only, on a graphics card if you have one.")


def add_to_finished(args: argparse.Namespace, name: str) -> bool:
    """Train a decoder for a run that is done already. False when the run is not done.

    The other parts, the settings and the report of the run stay as they are.
    """
    from flow3d.core.pipeline import Pipeline
    from flow3d.core.runs import RunFolder

    if args.resume is None or not (args.resume / "state.json").exists():
        return False
    folder = RunFolder(args.resume)
    if folder.state != "done":
        return False
    if args.workers > 1:
        raise SettingsError("a decoder for a finished run is trained by one worker")
    if args.changes or args.go_on:
        raise SettingsError("a finished run keeps its settings: give only --resume DIR")
    limit = None if args.stop_after is None else time.perf_counter() + args.stop_after * 60
    pipeline = Pipeline(folder, args.device)
    pipeline.load()
    pipeline.stop_at = limit
    print(f"Adding {name} to {folder.path}. Press Ctrl+C to stop, and start again to go on.")
    pipeline.train_decoder(name)
    folder.drop_older()
    return True


def show(report: dict | None, folder: Path | None = None) -> None:
    """The few numbers a learner looks at first."""
    if report is None:
        return
    a, g, m = report["autoencoder"], report["generator"], report["mesh"]
    print()
    print(f"  autoencoder F-score at 2%: {a['fscore_2pct']['mean']:.2f} (1.00 is perfect)")
    print(f"  clean, closed meshes:      {m['clean_closed_rate']:.0%} of {g['samples']} new shapes")
    print(f"  time to make one shape:    {report['speed']['seconds_per_asset']:.3f} s")
    print(f"  {report.get('notes', '')}")
