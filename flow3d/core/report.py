"""Report cards: quality, time, cost, hardware, settings, seed and pictures of one run."""

import json
import platform
import tomllib
from pathlib import Path

import jsonschema
import torch

from flow3d.core.runs import RunFolder
from flow3d.core.settings import Settings

SCHEMA = Path(__file__).with_name("report-card.schema.json")
PARTS = Path(__file__).parents[1] / "components.toml"


def check_report(report: dict) -> None:
    """Raise an error that names the first field that breaks the format."""
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    problem = jsonschema.exceptions.best_match(
        jsonschema.Draft202012Validator(schema).iter_errors(report)
    )
    if problem is not None:
        where = ".".join(str(p) for p in problem.absolute_path) or "the report"
        raise ValueError(f"report card, {where}: {problem.message}")


def hardware(device: torch.device) -> dict:
    """The device a run used, without anything that identifies its owner."""
    if device.type == "cuda":
        facts = torch.cuda.get_device_properties(device)
        return {
            "device": facts.name,
            "count": torch.cuda.device_count(),
            "memory_gb": round(facts.total_memory / 1e9, 1),
        }
    name = f"{platform.system()} {platform.machine()} {device.type}"
    return {"device": name, "count": 1, "memory_gb": round(machine_memory_gb(), 1)}


def machine_memory_gb() -> float:
    """Total memory of this computer in GB."""
    import ctypes
    import os

    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9

    class Status(ctypes.Structure):  # Windows
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *[(f"n{i}", ctypes.c_ulonglong) for i in range(7)],
        ]

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.n0 / 1e9


def reused_parts(settings: Settings) -> list[dict]:
    """The pretrained parts that a run uses, with their licenses."""
    used = set()
    if settings.finetune is not None and settings.finetune.from_run.startswith("reused:"):
        used = {"shape_flow", "shape_coder", "large_image_encoder"}
    known = tomllib.loads(PARTS.read_text(encoding="utf-8"))["component"]
    encoder = settings.condition.image_encoder
    if not used and encoder.startswith("reused:"):
        used = {p["id"] for p in known if p["name"].lower() == encoder[7:]}
    return [{"id": p["id"], "license": p["license"]} for p in known if p["id"] in used]


def write_report(
    run: RunFolder,
    *,
    model: str,
    card: str,
    device: torch.device,
    autoencoder: dict,
    generator: dict,
    mesh: dict,
    speed: dict,
    images: list[str],
    usd: float = 0.0,
    price_source: str = "own computer, electricity not counted",
    notes: str = "",
) -> dict:
    """Put a report card together, check it, and save it as report.json."""
    s = run.settings
    report = {
        "schema_version": 1,
        "run_id": run.path.name,
        "model": model,
        "size": s.run.size,
        "seed": s.run.seed,
        "settings_sha256": s.sha256(),
        "code_version": run.code_version,
        "data_card": card,
        "categories": s.data.categories or [card.replace("-", " ")],
        "hardware": hardware(device),
        "cost": {
            "wall_hours": round(run.seconds() / 3600, 4),
            "usd": usd,
            "price_source": price_source,
            "stage_hours": {k: round(v / 3600, 4) for k, v in run.seconds_by_stage().items()},
        },
        "autoencoder": autoencoder,
        "generator": generator,
        "mesh": mesh,
        "speed": speed,
        "reused_parts": reused_parts(s),
        "images": images,
    }
    if notes:
        report["notes"] = notes
    return save_report(run, report)


def save_report(run: RunFolder, report: dict) -> dict:
    """Check a report card and write it into its run folder."""
    check_report(report)
    text = json.dumps(report, indent=2) + "\n"
    (run.path / "report.json").write_text(text, encoding="utf-8", newline="\n")
    return report


def correct_hours(run: RunFolder, report: dict, usd_per_hour: float | None = None) -> dict:
    """Write the final hours into a report, and the cost when the price of an hour is known.

    A report cannot know its own time while it is being made, so this happens afterward.
    """
    cost = report["cost"]
    hours = run.seconds() / 3600
    cost["wall_hours"] = round(hours, 4)
    cost["stage_hours"] = {k: round(v / 3600, 4) for k, v in run.seconds_by_stage().items()}
    if usd_per_hour is not None:
        cost["usd"] = round(hours * usd_per_hour, 2)
        cost["price_source"] = f"US${usd_per_hour:g} an hour for the whole computer, as given"
    return save_report(run, report)
