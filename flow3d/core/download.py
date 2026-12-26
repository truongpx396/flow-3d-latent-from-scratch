"""Downloads that can continue, and that are checked against a fingerprint."""

import hashlib
import os
import shutil
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIECE = 1 << 20  # bytes read at once


class WrongHash(RuntimeError):
    """A downloaded file is not the file that was promised."""


def file_hash(path: Path) -> str:
    """The SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while piece := f.read(PIECE):
            digest.update(piece)
    return digest.hexdigest()


def download(url: str, target: Path, size: int, sha256: str) -> str:
    """Get one file. Returns "ready", "continued" or "downloaded"."""
    if target.exists() and file_hash(target) == sha256:
        return "ready"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have >= size:  # complete but never checked, or wrong: the hash below decides
        have = have if have == size else 0
    if have < size:
        request = urllib.request.Request(url, headers={"User-Agent": "flow3d-fetch"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        with urllib.request.urlopen(request, timeout=60) as answer:
            if have and answer.status != 206:  # this server always sends the whole file
                have = 0
            with open(part, "ab" if have else "wb") as out:
                shutil.copyfileobj(answer, out, PIECE)
    found = file_hash(part)
    if found != sha256:
        part.unlink()
        raise WrongHash(f"{target.name} is damaged or was changed (hash {found[:12]}...). Deleted.")
    os.replace(part, target)
    return "continued" if have else "downloaded"


def reused_part(part: str, say=print) -> Path:
    """The file of a pretrained part from flow3d/components.toml. Fetched once, then kept."""
    listed = tomllib.loads((ROOT / "flow3d/components.toml").read_text(encoding="utf-8"))
    entry = next(c for c in listed["component"] if c["id"] == part)
    target = ROOT / "downloads" / "parts" / f"{entry['name'].lower()}{Path(entry['file']).suffix}"
    if not target.exists():
        size = entry["bytes"] / 1e6
        say(f"fetching {entry['name']} once: {size:.0f} MB, license {entry['license']}")
    address = f"{entry['url']}/resolve/{entry['revision']}/{entry['file']}"
    download(address, target, entry["bytes"], entry["sha256"])
    return target
