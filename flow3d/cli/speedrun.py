"""flow3d speedrun: the whole model with one command, from shapes to a report card.

One recipe, three sizes. The files in speedrun/configs/ differ only in their settings.
"""

import argparse
import time
from pathlib import Path

from flow3d.cli.common import add_run_options, add_to_finished, show, train
from flow3d.core.settings import Settings, SettingsError, load

# A number for each stage, what it does, and the names that the run folder uses for it.
STAGES = [
    ("S0", "read and check the data", ("data",)),
    ("S1", "structure autoencoder", ("structure_autoencoder",)),
    ("S2", "shape autoencoder", ("autoencoder",)),
    ("S3", "save latents and photo features", ("features",)),
    ("S4", "structure generator", ("structure_generator",)),
    ("S5", "detail generator", ("generator",)),
    ("S6", "materials and splats", ("material_generator", "splats")),
    ("S7", "scores and report", ("report",)),
]
LIMITS = {"smoke": (0.5, 0.0), "baseline": (24.0, 50.0), "pro": (8.0, 300.0)}  # hours, US dollars
ADDITIONS = ("materials", "splats")
PAINTED = {"toy_furniture": "painted_furniture", "bands": "painted_bands"}


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("--size", default="smoke", choices=tuple(LIMITS))
    parser.add_argument("--add", default="", metavar="PARTS", help="materials, splats, or both")
    parser.add_argument(
        "--from-scratch-encoder", action="store_true", help="train our own small image encoder"
    )
    parser.add_argument(
        "--usd-per-hour", type=float, metavar="N", help="rent of the whole computer, for the report"
    )
    parser.add_argument(
        "--over-limit", action="store_true", help="go on when the run needs more than its limit"
    )
    add_run_options(parser)


# ---------------------------------------------------------------------------------- the recipe


def config_file(size: str) -> Path:
    """The settings of a size. They live in the repository, so that learners can read them."""
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        path = root / "speedrun" / "configs" / f"{size}.toml"
        if path.exists():
            return path
    raise SettingsError(
        f"speedrun/configs/{size}.toml was not found. Run this inside the project folder."
    )


def additions(text: str) -> tuple[str, ...]:
    """The parts named with --add."""
    parts = tuple(p.strip() for p in text.split(",") if p.strip())
    if set(parts) - set(ADDITIONS):
        raise SettingsError(f"--add knows {' and '.join(ADDITIONS)}, not {text!r}")
    return parts


def recipe_changes(size: str, add: tuple = (), scratch: bool = False) -> list[str]:
    """What the options change in the settings of a size."""
    s, name, changes = load(config_file(size)), f"speedrun-{size}", []
    if "materials" in add and s.autoencoder.name != "materials":
        name += "-materials"
        changes += [
            f"data.source={PAINTED[s.data.source]}",
            "autoencoder.name=materials",
            "generator.name=three_stage",
        ]
    if scratch and not s.condition.image_encoder.startswith("scratch:"):
        name += "-scratch"
        changes.append("condition.image_encoder=scratch:tiny")
    return [*changes, f"run.name={name}"] if changes else []


def recipe(size: str, add: tuple = (), scratch: bool = False, changes: tuple = ()) -> Settings:
    """The complete settings of one size."""
    return load(config_file(size), [*recipe_changes(size, add, scratch), *changes])


# ---------------------------------------------------------------------------------- the plan


def check_data(pipeline) -> list[str]:
    """Stage S0: does the data fit the recipe? Returns what it found, in plain words."""
    from flow3d.core.stages import kinds_of

    s, said = pipeline.settings, []
    counts = {split: len(pipeline.items(split)) for split in ("train", "test")}
    for split, count in counts.items():
        if count < 4:
            raise SettingsError(f"the {split} split has only {count} shapes, and needs at least 4")
    said.append(f"{counts['train']:,} shapes to learn from, {counts['test']:,} kept for the test")
    known = [set(kinds_of(pipeline.source, split)) for split in ("train", "test")]
    if known[0] and known[0] != known[1]:
        said.append(f"careful: only one split has {', '.join(sorted(known[0] ^ known[1]))}")
    wanted = set(s.data.categories)
    if wanted and known[0] - wanted:
        raise SettingsError(
            f"the data has {', '.join(sorted(known[0] - wanted))}, and data.categories does not"
        )
    if known[0] and wanted - known[0]:
        said.append(f"careful: nothing to learn from for {', '.join(sorted(wanted - known[0]))}")
    said.append(f"kinds: {', '.join(s.data.categories or sorted(known[0])) or 'not known'}")
    if s.data.pack:
        from flow3d.data.credits import read_credits

        credits = read_credits(Path(s.data.pack)) or {}
        names = {r["id"] for r in pipeline.source.report["shapes"] if r["kept"]}
        if names - set(credits):
            raise SettingsError(f"CREDITS.csv in {s.data.pack} does not name every object")
        said.append(f"licenses: {', '.join(sorted({credits[n]['license'] for n in names}))}")
    return said


def paint_share(pipeline) -> float:
    """How much of the autoencoder's time the materials take, from 0 to 1."""
    from flow3d.core.fit import seconds_per_step

    coder = pipeline.autoencoder
    if pipeline.settings.autoencoder.name != "materials":
        return 0.0
    shapes = pipeline.items("train")
    some = shapes[slice(0, min(pipeline.settings.train.batch_size, len(shapes)))]
    some = some.to(pipeline.device)
    alone = seconds_per_step(coder.shape, lambda model, step: model.loss(some))
    both = seconds_per_step(coder, lambda model, step: model.loss(some))
    return min(1.0, max(0.0, 1 - alone / both))


def table(minutes: dict[str, float], share: float = 0.0) -> list[str]:
    """Minutes of the parts of a run as lines, one for each stage. share: see `paint_share`."""
    paint = minutes.get("autoencoder", 0.0) * share
    lines = []
    for number, words, names in STAGES:
        spent = sum(minutes.get(n, 0.0) for n in names)
        spent += {"S2": -paint, "S6": paint}.get(number, 0.0)
        shown = "-" if spent == 0 else f"{spent:.1f} min" if spent < 90 else f"{spent / 60:.1f} h"
        lines.append(f"  {number}  {words:32} {shown:>9}")
    return lines


def limit_hours(size: str, usd_per_hour: float | None) -> float:
    """How long a run of this size may take: its hours, or less when the money ends first."""
    hours, usd = LIMITS[size]
    return min(hours, usd / usd_per_hour) if usd_per_hour and usd else hours


def check_limit(size: str, spent: float, needed: float, usd_per_hour: float | None) -> str:
    """Compare hours with the limit of a size. Raises an error when they do not fit."""
    limit = limit_hours(size, usd_per_hour)
    text = f"limit of the size {size}: {limit:.1f} h, spent so far: {spent:.1f} h"
    if spent + needed <= limit or size not in LIMITS:
        return text
    advice = "eight cards share the work with --workers 8" if size == "pro" else "use a faster card"
    raise SettingsError(
        f"this run needs about {needed:.1f} more hours, and has spent {spent:.1f}. The {text}. "
        f"Either {advice}, or add --over-limit. The report then shows that the limit was missed."
    )


# ---------------------------------------------------------------------------------- the command


def planner(args: argparse.Namespace):
    """What `train` calls before the question: check the data, show the stages, keep the limit."""

    def look(pipeline, needs) -> None:
        size = pipeline.settings.run.size
        print("S0 data:")
        for line in check_data(pipeline):
            print(f"  {line}")
        print("Stages that are left (estimate):")
        print("\n".join(table(needs.stages, paint_share(pipeline))))
        if args.usd_per_hour:
            needs.usd = needs.minutes / 60 * args.usd_per_hour
        if size not in LIMITS or size == "smoke" or args.over_limit:
            return  # a slow laptop may take its time
        spent = 0.0 if pipeline.folder is None else pipeline.folder.seconds() / 3600
        print(check_limit(size, spent, needs.minutes / 60, args.usd_per_hour))
        end = time.perf_counter() + 3600 * (limit_hours(size, args.usd_per_hour) - spent)
        pipeline.stop_at = end if pipeline.stop_at is None else min(end, pipeline.stop_at)

    return look


def finish(folder, usd_per_hour: float | None) -> dict:
    """Write the real hours and the cost into the report, and compare them with the limit."""
    from flow3d.core.report import correct_hours

    report = folder.report()
    if usd_per_hour is not None:
        report = correct_hours(folder, report, usd_per_hour)
    show(report)
    minutes = {k: 60 * v for k, v in report["cost"]["stage_hours"].items()}
    print("\nTime of each stage (measured):")
    print("\n".join(table(minutes)))
    if folder.settings.autoencoder.name == "materials":
        print("  S2 also contains the material half of the autoencoder.")
    size, hours = report["size"], report["cost"]["wall_hours"]
    if size in LIMITS:
        limit = LIMITS[size]
        inside = hours <= limit[0] and (not limit[1] or report["cost"]["usd"] <= limit[1])
        money = f", US${report['cost']['usd']:.2f} of US${limit[1]:.0f}" if limit[1] else ""
        print(f"\n{'Inside' if inside else 'OVER'} the limit of the size {size}: "
              f"{hours:.2f} of {limit[0]:g} hours{money}")  # fmt: skip
    print(f"\nReport card: {folder.path / 'report.json'}")
    print(f"Try it:      flow3d demo --run {folder.path}")
    print(f"Share it:    flow3d submit {folder.path / 'report.json'}")
    return report


def run(args: argparse.Namespace) -> int:
    """Train every stage, write the report card, and maybe add splats. Finished stages are kept."""
    from flow3d.core.runs import RunFolder

    add = additions(args.add)
    if args.usd_per_hour is not None and args.usd_per_hour < 0:
        raise SettingsError("--usd-per-hour must not be negative")
    if args.resume is None:
        args.changes[:0] = recipe_changes(args.size, add, args.from_scratch_encoder)
        config = config_file(args.size)
    else:
        config = None
        if (args.resume / "state.json").exists():
            old = RunFolder(args.resume).settings
            if "materials" in add and old.autoencoder.name != "materials":
                raise SettingsError("materials belong to the training. Start a new run with them")
    also = "splats" if "splats" in add else ""
    report = train(args, config, "m4", planner(args), also)  # the speedrun is milestone 4
    if report is None:
        return 0
    path = (args.resume.parent if args.resume else args.runs) / report["run_id"]
    if also and not RunFolder(path).finished("splats"):
        args.resume, args.changes, args.go_on = path, [], False
        args.workers = 1
        add_to_finished(args, "splats")
    folder = RunFolder(path)
    if also:
        from flow3d.core.report import correct_hours

        correct_hours(folder, folder.report())
    finish(folder, args.usd_per_hour)
    return 0
