"""Check flow3d/components.toml, the list of pretrained parts (data model, section 12)."""

import tomllib
from pathlib import Path

FIELDS = ("id", "name", "revision", "url", "license", "commercial_use", "scope")
FIELDS += ("replacement", "notes")
SCOPES = ("core", "practitioner", "bonus")
CORE_IDS = ("image_encoder", "image_encoder_base", "background_remover")


def problems(root: Path) -> list[str]:
    """What is wrong, in plain words."""
    path = root / "flow3d" / "components.toml"
    if not path.exists():
        return ["add flow3d/components.toml"]
    out = []
    for i, part in enumerate(tomllib.loads(path.read_text(encoding="utf-8"))["component"], 1):
        name = part.get("name", f"component {i}")
        out += [f"{name}: add {f}" for f in FIELDS if part.get(f) in (None, "")]
        if part.get("scope") not in SCOPES:
            out.append(f"{name}: scope must be one of {', '.join(SCOPES)}")
        if part.get("scope") == "core":
            if part.get("commercial_use") is not True:
                out.append(f"{name}: core parts must allow commercial use")
            if part.get("id") not in CORE_IDS:
                out.append(f"{name}: core parts can only be {' or '.join(CORE_IDS)}")
        if part.get("revision") in ("main", "latest"):
            out.append(f"{name}: name an exact revision, not {part['revision']!r}")
    return out
