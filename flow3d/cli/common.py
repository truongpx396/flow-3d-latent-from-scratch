"""What every command shares: options, opening a run, and the question before a long run."""

import argparse
from pathlib import Path

from flow3d.core.settings import Settings, SettingsError, check, load, parse_change

# These change how long a run may take, never what it learns. So a resumed run may change them.
SAFE_ON_RESUME = {"train.max_minutes", "train.save_every_minutes", "train.stage"}


def add_run_options(parser: argparse.ArgumentParser) -> None:
    """Options of every command that trains."""
    parser.add_argument("--resume", type=Path, metavar="DIR", help="continue a stopped run")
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


def train(args: argparse.Namespace, config: Path | None, model_id: str) -> dict | None:
    """Show what the run needs, ask if it is long, then train and report."""
    from flow3d.core.estimate import confirm
    from flow3d.core.pipeline import Pipeline

    settings, make_folder = open_or_create(args, config)
    pipeline = Pipeline(settings, args.device, model_id)
    if args.resume is not None:
        pipeline.folder = make_folder()
        if pipeline.folder.state == "done":
            print(f"{args.resume} is already finished. Its report is in {args.resume}/report.json")
            return pipeline.folder.report()
    print("Timing a few steps ...", flush=True)
    confirm(pipeline.estimate(), args.runs, args.yes)
    if pipeline.folder is None:  # only now, so that a declined run leaves nothing behind
        pipeline.folder = make_folder()
    print(f"Run folder: {pipeline.folder.path}")
    return pipeline.run()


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
