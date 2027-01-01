"""flow3d train: train one stage from a settings file."""

import argparse
import tempfile
from pathlib import Path

from flow3d.cli.common import add_run_options, add_to_finished, show, train
from flow3d.core.settings import Settings, SettingsError, from_dict, merge, parse_change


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
            "splats",
            "distill",
            "finetune",
        ),
        metavar="{autoencoder,generator,splats,distill,finetune}",
        help="autoencoder stops after the first half; generator trains what is missing and "
        "reports; splats trains the splat decoder, also for a finished run; distill makes a fast "
        "copy of a finished run; finetune teaches a finished run new shapes. Two-stage models can "
        "also stop after structure_autoencoder or structure_generator",
    )
    parser.add_argument("--teacher", type=Path, metavar="DIR", help="for distill: a finished run")
    parser.add_argument("--base", metavar="DIR", help='for finetune: a finished run, or "triposg"')
    parser.add_argument("--config", type=Path, metavar="FILE", help="a settings file")
    add_run_options(parser)


def distill_settings(teacher: Path, changes: list[str] | tuple = ()) -> Settings:
    """Settings for a fast copy of a finished run. Everything else stays as in the teacher."""
    from flow3d.core.runs import RunFolder
    from flow3d.distill.few_step import check_kind

    if not (Path(teacher) / "state.json").exists():
        raise SettingsError(f"{teacher} is not a run folder: it has no state.json")
    old = RunFolder(teacher).settings
    if old.generator.name == "few_step":
        raise SettingsError(f"{teacher} is a fast copy already. Use its teacher")
    check_kind(old.generator.name)
    quick = {
        "run": {"name": f"{old.run.name}-fast"},
        "autoencoder": {"from_run": str(teacher)},
        "generator": {"name": "few_step", "grow_from": 0},
        "distill": {"from_run": str(teacher), "generator": old.generator.name},
        "train": {"stage": "generator", "steps": max(1, old.train.steps // 4)},
        "optim": {"name": "adamw", "lr": 1e-3},
        "sample": {"steps": 4},
    }
    for change in changes:
        section, name, value = parse_change(change)
        quick.setdefault(section, {})[name] = value
    return from_dict(merge(old.to_dict(), quick))


def finetune_settings(base: str, changes: list[str] | tuple = ()) -> Settings:
    """Settings that teach a finished run something new. Its own form stays as it is."""
    from flow3d.core.runs import RunFolder
    from flow3d.finetune.lora import check_base

    if not (Path(base) / "state.json").exists():
        raise SettingsError(f"{base} is not a run folder: it has no state.json")
    old = RunFolder(base).settings
    check_base(old.generator.name)
    new = {
        "run": {"name": f"{old.run.name}-tuned"},
        "autoencoder": {"from_run": str(base)},
        "generator": {"name": "lora_flow", "grow_from": 0},
        "finetune": {"from_run": str(base)},
        "train": {"stage": "generator", "steps": max(1, old.train.steps // 4)},
        "optim": {"name": "adamw", "lr": 1e-3},
    }
    for change in changes:
        section, name, value = parse_change(change)
        new.setdefault(section, {})[name] = value
    made = from_dict(merge(old.to_dict(), new))
    if made.data == old.data:
        raise SettingsError(
            "the new shapes are missing. Give them as changes, for example "
            "data.categories=['lamp'], or data.source=pack data.pack=FOLDER"
        )
    return made


def finetune(args: argparse.Namespace) -> int:
    """Train small additions to a finished run, or to TripoSG."""
    if args.resume is None and args.base is None:
        raise SettingsError("finetune needs a finished run with --base, or --resume DIR")
    if args.resume is not None:
        report = train(args, None, "custom")
    elif args.base == "triposg":
        if args.config is None:
            raise SettingsError(
                "TripoSG needs a settings file: "
                "--config chapters/ch21_fine_tuning/configs/full.toml"
            )
        report = train(args, args.config, "custom")
    else:
        with tempfile.TemporaryDirectory() as folder:
            made = finetune_settings(args.base, args.changes).save(Path(folder) / "tuned.toml")
            args.changes = []
            report = train(args, made, "custom")
    if report is None:  # only the data was prepared
        return 0
    show(report)
    print("  before and after: flow3d eval --run RUN_FOLDER --compare base")
    return 0


def run(args: argparse.Namespace) -> int:
    """Train, then print the main numbers."""
    if args.stage == "splats" and add_to_finished(args, "splats"):
        return 0
    if args.stage == "finetune":
        return finetune(args)
    if args.stage != "distill":
        args.changes.append(f"train.stage={args.stage}")
        show(train(args, args.config, "custom"))
        return 0
    if args.resume is None:
        if args.teacher is None:
            raise SettingsError("distill needs a finished run with --teacher, or --resume DIR")
        with tempfile.TemporaryDirectory() as folder:  # the final settings go into the run folder
            made = distill_settings(args.teacher, args.changes).save(Path(folder) / "fast.toml")
            args.changes = []
            report = train(args, made, "custom")
        if report is None:  # only the data was prepared
            return 0
        show(report)
        print(f"  compare: flow3d eval --run RUN_FOLDER --compare {args.teacher}")
        return 0
    show(train(args, None, "custom"))
    return 0
