"""Start a new chapter from templates/chapter/.

    python tools/new_chapter.py ch08 efficient_training
    python tools/new_chapter.py appC cameras --title "Cameras in One Page"

Adapted from Omni-from-Scratch (https://github.com/truongpx396/Omni-from-scratch), Apache-2.0.
Changes: part and title come from curriculum/chapters.toml, and appendices get only two files.

The new folder contains `TODO(fill)` wherever you have to write something.
tools/check_chapters.py lists what is left.
"""

import argparse
import datetime
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPENDIX_FILES = ("chapter.toml", "main.py")


def values(name: str, title: str | None, root: Path) -> dict[str, str]:
    """What replaces each @WORD@ in the template."""
    plan = tomllib.loads((root / "curriculum/chapters.toml").read_text(encoding="utf-8"))
    known = {c["id"]: c for c in plan["chapter"]}
    if name.startswith("ch") and name not in known:
        raise SystemExit(f"error: add {name} to curriculum/chapters.toml first")
    planned = known.get(name, {"part": "appendix", "title": title})
    if not (title or planned["title"]):
        raise SystemExit("error: an appendix needs --title")
    title = title or planned["title"]
    today = datetime.date.today().isoformat()
    return {"ID": name, "TITLE": title, "LOWER": title.lower(), "PART": planned["part"],
            "TODAY": today}  # fmt: skip


def create(name: str, slug: str, title: str | None = None, root: Path = ROOT) -> Path:
    """Copy the template and fill in what is known. Returns the new folder."""
    if not re.fullmatch(r"ch\d\d|app[A-Z]", name):
        raise SystemExit("error: write the id like ch08 or appC")
    if not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", slug):
        raise SystemExit("error: the short name may use only a-z, 0-9 and _, such as sparse_voxels")
    chapter = name.startswith("ch")
    parent, start = (root / "chapters", name) if chapter else (root / "appendix", name[3:])
    if list(parent.glob(f"{start}_*")):
        raise SystemExit(f"error: {name} exists already in {parent.name}/")
    words, target = values(name, title, root), parent / f"{start}_{slug}"
    source = root / "templates" / "chapter"
    if chapter:
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        target.mkdir(parents=True)
        for file in APPENDIX_FILES:
            shutil.copy(source / file, target / file)
    for path in (p for p in target.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"@([A-Z]+)@", lambda m: words[m.group(1)], text)
        path.write_text(text, encoding="utf-8", newline="\n")
    return target


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("id", help="such as ch08 or appC")
    parser.add_argument("slug", help="short name for the folder, such as sparse_voxels")
    parser.add_argument("--title", help="default: the title in curriculum/chapters.toml")
    args = parser.parse_args(argv)
    target = create(args.id, args.slug, args.title)
    print(f"Created {target.relative_to(ROOT).as_posix()}")
    print(f"Next: fill in every TODO(fill), then run python tools/check_chapters.py {args.id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
