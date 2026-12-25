# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

import csv
import tomllib
from pathlib import Path

ALLOWED = ("CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "MIT", "Apache-2.0", "ODC-BY-1.0")
CREDIT_COLUMNS = ("object_id", "title", "creator", "license", "link", "changes")


def read_credits(folder: Path) -> dict[str, dict] | None:
    """The rows of CREDITS.csv by object id, or None when there is no such file."""
    path = Path(folder) / "CREDITS.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    missing = [c for c in CREDIT_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}")
    return {row["object_id"]: row for row in rows}


def read_opt_outs(folder: Path) -> set[str]:
    """Object ids whose creators do not want their work used for training."""
    path = Path(folder) / "OPT_OUT.txt"
    return set(path.read_text(encoding="utf-8").split()) if path.exists() else set()


def license_problem(credit: dict | None, opted_out: set[str] = frozenset()) -> str:
    """Why this object may not be used for training, or an empty text when it may."""
    if credit is None or not credit["license"].strip():
        return "no license is written down, so all rights stay with the creator"
    if credit["object_id"] in opted_out:
        return "the creator opted out"
    if credit["license"] not in ALLOWED:
        return f"the license {credit['license']} does not allow every use"
    if not credit["creator"].strip():
        return "the creator is unknown, so we cannot give credit"
    return ""


CARD_FIELDS = ("id", "source_url", "revision", "license", "object_licenses", "commercial_use")
CARD_FIELDS += ("objects", "bytes", "categories", "filters", "split_rule", "known_problems")
CARD_FIELDS += ("alternative", "sample")


def read_card(path: Path) -> dict:
    """The fields of a dataset card: TOML between two lines of three plus signs."""
    parts = Path(path).read_text(encoding="utf-8").split("+++")
    if len(parts) < 3:
        raise ValueError(f"{path} must start with TOML between two +++ lines")
    return tomllib.loads(parts[1])


def card_problems(card: dict) -> list[str]:
    """Everything that is missing or not allowed in a dataset card."""
    out = [f"add {name}" for name in CARD_FIELDS if card.get(name) in (None, "", [], {})]
    if card.get("commercial_use") is not True:
        out.append("commercial_use must be true for data on the main path")
    for name in card.get("object_licenses", []):
        if name not in ALLOWED:
            out.append(f"the object license {name} is not on the allowed list")
    for name in ("objects", "bytes", "categories"):
        counts = card.get(name, {})
        if not isinstance(counts, dict) or not all(isinstance(n, int) for n in counts.values()):
            out.append(f"{name} must give a whole number for each group")
    return out
