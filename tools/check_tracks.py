"""Check curriculum/tracks.toml (data model, section 2)."""

import tomllib
from pathlib import Path

IDS = ("laptop", "single_gpu", "scale_up", "practitioner")
SIZES = ("smoke", "baseline", "pro", "none")
FIELDS = ("id", "hardware", "audience", "study_hours", "capstone_size")


def read(root: Path) -> list[dict]:
    """All tracks."""
    path = root / "curriculum" / "tracks.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")).get("track", []) if path.exists() else []


def problems(root: Path) -> list[str]:
    """What is wrong, in plain words."""
    if not (root / "curriculum" / "tracks.toml").exists():
        return ["add curriculum/tracks.toml with the four tracks"]
    tracks, out = read(root), []
    for i, track in enumerate(tracks, 1):
        name = track.get("id", f"track {i}")
        out += [f"{name}: add {f}" for f in FIELDS if f not in track]
        if track.get("capstone_size", "none") not in SIZES:
            out.append(f"{name}: capstone_size must be one of {', '.join(SIZES)}")
        hours = track.get("study_hours", 1)
        if not isinstance(hours, int | float) or hours <= 0:
            out.append(f"{name}: study_hours must be a number above 0")
    if sorted(t.get("id", "") for t in tracks) != sorted(IDS):
        out.append(f"there must be exactly these tracks: {', '.join(IDS)}")
    return out
