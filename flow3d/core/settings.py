"""Settings files: TOML in, checked and typed Python out.

The format and rules are in specs/001-3d-latent-curriculum/contracts/config-schema.md.
"""

import difflib
import hashlib
import tomllib
import types
import typing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import tomli_w


class SettingsError(ValueError):
    """A settings file or a command-line change that cannot be used."""


@dataclass
class Run:
    """Name, size and seed of a run."""

    name: str = "run"
    size: str = "smoke"
    seed: int | None = None


@dataclass
class Data:
    """Which shapes to use."""

    source: str = "formula"
    pack: str = ""
    folder: str = ""
    categories: list[str] = field(default_factory=list)
    grid: int = 32
    train_shapes: int = 4000
    test_shapes: int = 256


@dataclass
class AutoencoderSettings:
    """The part that squeezes shapes."""

    name: str = "simple"
    latent_tokens: int = 64
    latent_channels: int = 64
    width: int = 128
    layers: int = 3
    points: int = 512
    from_run: str = ""  # take the trained one of this run folder


@dataclass
class GeneratorSettings:
    """The part that makes new latents."""

    name: str = "simple"
    width: int = 192
    layers: int = 4
    heads: int = 6
    predict: str = "clean"
    time_sampling: str = "middle"
    grow_from: int = 0
    pack: int = 1  # 2 joins 2 x 2 x 2 tokens of the detail into one, only for staged generators


@dataclass
class Structure:
    """The rough-structure model of the two-stage generator."""

    grid: int = 32
    latent_grid: int = 8
    width: int = 512
    layers: int = 12
    heads: int = 8
    from_run: str = ""  # take both trained structure models of this run folder


@dataclass
class Distill:
    """What the few-step generator learns from."""

    from_run: str = ""  # the finished run of the teacher
    generator: str = "dense_flow"  # the teacher's generator, whose form the student copies
    paths: int = 2000  # how many walks of the teacher to save
    teacher_steps: int = 24  # steps of each walk, a multiple of sample.steps


@dataclass
class Finetune:
    """How a finished generator learns something new."""

    from_run: str = ""  # the finished run to start from, or "reused:triposg"
    rank: int = 8  # how large the small extra matrices are
    scale: float = 1.0  # how strongly they count. 0 gives back the old model


@dataclass
class DecoderSettings:
    """The part that writes files."""

    name: str = "simple"
    faces: int = 20000  # triangles in the finished mesh, for "clean_mesh"
    texture: int = 1024  # pixels per side of its pictures


@dataclass
class ReporterSettings:
    """The part that judges a run."""

    name: str = "simple"


@dataclass
class Condition:
    """What guides the generator."""

    image_encoder: str = "none"
    drop_rate: float = 0.1


@dataclass
class Train:
    """How long and how to train."""

    stage: str = "generator"
    steps: int = 1000
    autoencoder_steps: int = 0  # for every autoencoder and the splats. 0 means: same as steps
    structure_steps: int = 0  # for the structure generator. 0 means: same as steps
    structure_batch: int = 0  # its tokens are few, so it can take more shapes. 0: same batch_size
    material_steps: int = 0  # for the material generator. 0 means: same as steps
    max_minutes: float = 60.0
    batch_size: int = 64
    accumulate: int = 1
    save_every_minutes: float = 5.0
    overfit_first: bool = True


@dataclass
class Optim:
    """The optimizer."""

    name: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 50


@dataclass
class Speed:
    """Speed-ups. Chapter 08 explains each one."""

    precision: str = "fp32"
    compile: bool = False
    grad_checkpointing: bool = False


@dataclass
class Sample:
    """How to generate."""

    steps: int = 25
    guidance: float = 1.0
    count: int = 16


@dataclass
class Settings:
    """All settings of one run."""

    run: Run = field(default_factory=Run)
    data: Data = field(default_factory=Data)
    autoencoder: AutoencoderSettings = field(default_factory=AutoencoderSettings)
    generator: GeneratorSettings = field(default_factory=GeneratorSettings)
    structure: Structure | None = None
    distill: Distill | None = None
    finetune: Finetune | None = None
    decoder: DecoderSettings = field(default_factory=DecoderSettings)
    reporter: ReporterSettings = field(default_factory=ReporterSettings)
    condition: Condition = field(default_factory=Condition)
    train: Train = field(default_factory=Train)
    optim: Optim = field(default_factory=Optim)
    speed: Speed = field(default_factory=Speed)
    sample: Sample = field(default_factory=Sample)

    def to_dict(self) -> dict:
        """Plain nested dictionaries, without empty sections."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def save(self, path: Path) -> Path:
        """Write the final settings as TOML."""
        Path(path).write_text(tomli_w.dumps(self.to_dict()), encoding="utf-8", newline="\n")
        return Path(path)

    def sha256(self) -> str:
        """A fingerprint that changes when any setting changes."""
        return hashlib.sha256(tomli_w.dumps(self.to_dict()).encode()).hexdigest()


CHOICES = {
    "run.size": ("smoke", "baseline", "pro", "custom"),
    "generator.predict": ("velocity", "clean"),
    "generator.time_sampling": ("middle", "uniform"),
    "train.stage": (
        "autoencoder",
        "generator",
        "structure_autoencoder",
        "structure_generator",
        "material_generator",
        "splats",
    ),
    "optim.name": ("adamw", "muon"),
    "speed.precision": ("fp32", "bf16", "fp16"),
}

POSITIVE = (
    "data.grid",
    "data.train_shapes",
    "data.test_shapes",
    "decoder.faces",
    "decoder.texture",
    "train.steps",
    "train.max_minutes",
    "train.batch_size",
    "train.accumulate",
    "train.save_every_minutes",
    "optim.lr",
    "sample.steps",
    "sample.count",
)


def _unknown(name: str, known: list[str], where: str) -> SettingsError:
    close = difflib.get_close_matches(name, known, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else f" Known names: {', '.join(known)}."
    return SettingsError(f"unknown setting {name!r} in {where}.{hint}")


def _convert(value, wanted, where: str):
    """Check one value against its type. Whole numbers are fine where decimals are expected."""
    if isinstance(wanted, types.UnionType):
        wanted = next(a for a in typing.get_args(wanted) if a is not type(None))
    base = typing.get_origin(wanted) or wanted
    if base is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    wrong_bool = isinstance(value, bool) and base is not bool
    if wrong_bool or not isinstance(value, base):
        raise SettingsError(f"{where} must be {base.__name__}, not {value!r}")
    if base is list and not all(isinstance(v, str) for v in value):
        raise SettingsError(f"{where} must be a list of text values")
    return value


def from_dict(raw: dict) -> Settings:
    """Turn nested dictionaries into checked settings."""
    sections = {f.name: f for f in fields(Settings)}
    made = {}
    for name, values in raw.items():
        if name not in sections:
            raise _unknown(name, list(sections), "the settings file")
        if not isinstance(values, dict):
            raise SettingsError(f"[{name}] must be a section, not a single value")
        cls = typing.get_type_hints(Settings)[name]
        if isinstance(cls, types.UnionType):
            cls = next(a for a in typing.get_args(cls) if a is not type(None))
        known = {f.name for f in fields(cls)}
        hints = typing.get_type_hints(cls)
        for key in values:
            if key not in known:
                raise _unknown(key, sorted(known), f"[{name}]")
        made[name] = cls(**{k: _convert(v, hints[k], f"{name}.{k}") for k, v in values.items()})
    settings = Settings(**made)
    check(settings)
    return settings


def check(s: Settings) -> None:
    """Rules that involve more than one value or type."""

    def get(path: str):
        section, key = path.split(".")
        return getattr(getattr(s, section), key)

    if s.run.seed is None:
        raise SettingsError("run.seed is required, so that a run can be repeated")
    for path, allowed in CHOICES.items():
        if get(path) not in allowed:
            raise SettingsError(f"{path} must be one of {', '.join(allowed)}, not {get(path)!r}")
    for path in POSITIVE:
        if not get(path) > 0:
            raise SettingsError(f"{path} must be more than 0")
    if s.train.save_every_minutes > 15:
        raise SettingsError("train.save_every_minutes must be 15 or less")
    if not 0 <= s.condition.drop_rate < 1:
        raise SettingsError("condition.drop_rate must be at least 0 and below 1")
    for section in ("generator", "structure"):
        part = getattr(s, section)
        if part is not None and part.width % part.heads:
            raise SettingsError(
                f"{section}.width ({part.width}) must divide evenly by "
                f"{section}.heads ({part.heads})"
            )
    staged = s.generator.name in ("two_stage", "three_stage")
    if staged != (s.structure is not None):
        raise SettingsError(
            "[structure] is needed for generator 'two_stage' or 'three_stage', and only for them"
        )
    if s.generator.pack not in ((1, 2) if staged else (1,)):
        raise SettingsError(
            "generator.pack must be 1, or 2 for generator 'two_stage' or 'three_stage'"
        )
    if (s.generator.name == "few_step") != (s.distill is not None):
        raise SettingsError(
            "[distill] is needed for generator 'few_step', and only for it. "
            "Let flow3d train distill --teacher DIR write these settings"
        )
    if (s.generator.name == "lora_flow") != (s.finetune is not None):
        raise SettingsError(
            "[finetune] is needed for generator 'lora_flow', and only for it. "
            "Let flow3d train finetune --base DIR write these settings"
        )
    if s.finetune is not None and (s.finetune.rank < 1 or s.finetune.scale < 0):
        raise SettingsError("finetune.rank must be at least 1, and finetune.scale at least 0")
    if s.distill is not None and (s.distill.paths < 1 or s.distill.teacher_steps % s.sample.steps):
        raise SettingsError(
            f"distill.teacher_steps ({s.distill.teacher_steps}) must be a multiple of "
            f"sample.steps ({s.sample.steps}), and distill.paths at least 1"
        )
    encoder = s.condition.image_encoder
    if encoder != "none" and encoder.split(":")[0] not in ("reused", "scratch"):
        raise SettingsError(
            "condition.image_encoder must be 'none', 'scratch:<name>' or 'reused:<name>'"
        )
    if encoder.startswith("reused:") and encoder[7:] not in reused_parts():
        raise SettingsError(f"{encoder!r} is not listed in flow3d/components.toml")
    if s.run.size == "smoke" and (s.data.source == "pack" or encoder.startswith("reused:")):
        raise SettingsError(
            "a smoke run must not need a download: use shapes made by formulas or bundled "
            "samples, and no 'reused:' part"
        )


def reused_parts() -> set[str]:
    """Names of the pretrained parts that the project allows."""
    path = Path(__file__).resolve().parents[1] / "components.toml"
    if not path.exists():
        return set()
    listed = tomllib.loads(path.read_text(encoding="utf-8")).get("component", [])
    return {c["name"].lower() for c in listed}


def merge(base: dict, extra: dict) -> dict:
    """Settings as nested dictionaries: `base`, with every value of `extra` on top."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for name, values in extra.items():
        if isinstance(values, dict) and isinstance(out.get(name), dict):
            out[name].update(values)
        else:
            out[name] = values
    return out


def parse_change(text: str) -> tuple[str, str, object]:
    """Split "train.batch_size=8" into section, name and value."""
    path, sep, value = text.partition("=")
    if not sep or path.count(".") != 1:
        raise SettingsError(f"write changes as section.name=value, not {text!r}")
    try:
        parsed = tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        parsed = value  # plain text does not need quotes on the command line
    section, name = path.split(".")
    return section, name, parsed


def load(path: Path | str, changes: list[str] | tuple = ()) -> Settings:
    """Read a settings file, apply `extends` (at most two levels) and command-line changes."""
    path = Path(path)
    if not path.exists():
        raise SettingsError(f"no such settings file: {path}")

    def read(p: Path) -> dict:
        try:
            return tomllib.loads(p.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as problem:
            raise SettingsError(f"{p.name} is not valid TOML: {problem}") from None

    raw = read(path)
    for level in range(3):
        if "extends" not in raw:
            break
        parent = path.parent / raw.pop("extends")
        if not parent.exists():
            raise SettingsError(f"{path.name} extends {parent.name}, which does not exist")
        if level == 2:
            raise SettingsError(f"{path.name} extends another file: only two levels are allowed")
        raw, path = merge(read(parent), raw), parent
    for change in changes:
        section, name, value = parse_change(change)
        if section not in raw:
            raw[section] = {}
        raw[section][name] = value
    return from_dict(raw)
