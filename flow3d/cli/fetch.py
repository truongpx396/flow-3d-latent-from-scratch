"""flow3d fetch: download a checkpoint or data pack, after showing its size and license.

Files are pinned to an exact revision, checked after the download, and continued when a download
was cut off. The rules are in specs/001-3d-latent-curriculum/contracts/artifact-manifest.md.
"""

import argparse
import re
import shutil
import tomllib
from pathlib import Path

from flow3d.core.download import WrongHash, download  # noqa: F401
from flow3d.core.settings import SettingsError

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("id", "kind", "made_by", "summary", "license", "commercial_use", "data_card", "url")
FIELDS += ("files",)
KINDS = ("checkpoint", "data")


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("id", nargs="?", help="what to download; leave empty to see the list")
    parser.add_argument("--to", type=Path, default=Path("downloads"), metavar="DIR")
    parser.add_argument("--yes", action="store_true", help="do not ask first")


def read_manifest(path: Path) -> list[dict]:
    """Everything that can be downloaded."""
    if not path.exists():
        return []
    return tomllib.loads(path.read_text(encoding="utf-8")).get("artifact", [])


def check_entry(entry: dict) -> list[str]:
    """What breaks the rules of the manifest, in plain words."""
    name = entry.get("id", "an entry without id")
    out = [f"{name}: add {f}" for f in FIELDS if f not in entry]
    if out:
        return out
    if entry["kind"] not in KINDS:
        out.append(f"{name}: kind must be checkpoint or data")
    if not re.search(r"@[0-9a-f]{7,40}$", entry["url"]):
        out.append(f"{name}: the url must end with an exact revision, such as @3f2a9c1")
    if entry["commercial_use"] is not True and not entry.get("optional", False):
        out.append(f"{name}: only optional entries may forbid commercial use")
    for f in entry["files"]:
        if not re.fullmatch(r"[0-9a-f]{64}", f.get("sha256", "")) or f.get("bytes", 0) <= 0:
            out.append(f"{name}: {f.get('name', 'a file')} needs a sha256 and its size in bytes")
        if ".." in Path(f.get("name", "")).parts or Path(f.get("name", "")).is_absolute():
            out.append(f"{name}: {f['name']} must stay inside its own folder")
        if entry["kind"] == "checkpoint" and not f.get("name", "").endswith(
            (".safetensors", ".toml", ".json")
        ):
            out.append(f"{name}: checkpoints must be safetensors, because others can hide code")
    if entry["kind"] == "data" and "CREDITS.csv" not in [f.get("name") for f in entry["files"]]:
        out.append(f"{name}: data packs need CREDITS.csv")
    return out


def file_url(url: str, name: str) -> str:
    """The web address of one file. hf://org/repo@revision points to Hugging Face."""
    found = re.fullmatch(r"hf://([\w.-]+/[\w.-]+)@([0-9a-f]+)", url)
    if found:
        return f"https://huggingface.co/{found.group(1)}/resolve/{found.group(2)}/{name}"
    return f"{url.rsplit('@', 1)[0].rstrip('/')}/{name}"


def describe(entry: dict) -> list[str]:
    """What the learner should know before downloading."""
    size = sum(f["bytes"] for f in entry["files"]) / 1e6
    use = "commercial use allowed" if entry["commercial_use"] else "NO commercial use"
    return [
        f"{entry['id']}: {entry['summary']}",
        f"  size:    {size:,.1f} MB in {len(entry['files'])} file(s)",
        f"  license: {entry['license']} ({use})",
        f"  source:  {entry['url']}",
        f"  data:    data/cards/{entry['data_card']}.md",
    ]


def run(args: argparse.Namespace, manifest: Path | None = None, ask=input) -> int:
    """Show the facts, ask, download and check."""
    entries = {e["id"]: e for e in read_manifest(manifest or ROOT / "artifacts/manifest.toml")}
    if args.id is None:
        for entry in entries.values():
            print("\n".join(describe(entry)))
        if not entries:
            print("Nothing to download yet. Chapters 00 to 07 make everything themselves.")
        return 0
    if args.id not in entries:
        names = ", ".join(entries) or "nothing yet"
        raise SettingsError(f"unknown download {args.id!r}. Available: {names}")
    entry = entries[args.id]
    wrong = check_entry(entry)
    if wrong:
        raise SettingsError("the manifest is not in order:\n  " + "\n  ".join(wrong))
    print("\n".join(describe(entry)))
    folder = args.to / entry["id"].replace("/", "-")
    need = sum(f["bytes"] for f in entry["files"])
    if shutil.disk_usage(Path.cwd()).free < need * 1.1:
        from flow3d.core.estimate import NotEnoughDisk

        raise NotEnoughDisk(f"this download needs {need / 1e9:.1f} GB of free disk space")
    if not args.yes and ask("Download? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing was downloaded.")
        return 0
    for f in entry["files"]:
        done = download(
            file_url(entry["url"], f["name"]), folder / f["name"], f["bytes"], f["sha256"]
        )
        print(f"  {folder / f['name']}: {done}, hash is right")
    return 0
