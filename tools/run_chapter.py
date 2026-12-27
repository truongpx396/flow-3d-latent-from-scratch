"""Run a lesson from top to bottom, and record what every cell prints and draws.

    python tools/run_chapter.py ch04            # run, and save expected/outputs.md and pictures
    python tools/run_chapter.py ch04 --dry      # run only

The pages show these recordings. Record again after every change to a lesson's code:
tools/check_chapters.py says when that is needed.
"""

import argparse
import contextlib
import datetime
import io
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import build_chapters

ROOT = Path(__file__).resolve().parents[1]


class Both(io.StringIO):
    """Keeps what is printed, and also shows it."""

    def write(self, text: str) -> int:
        """Print and keep."""
        sys.__stdout__.write(text)
        return super().write(text)


def run_lesson(chapter: Path, pictures: Path, skip: tuple = ("gpu", "long")) -> tuple[dict, list]:
    """Run every code cell in order. Returns the lesson's variables and each cell's output."""
    lesson = types.ModuleType("lesson")
    sys.modules["lesson"] = lesson  # dataclasses look their own module up
    before, old = Path.cwd(), os.environ.get("FLOW3D_PICTURES")
    os.chdir(chapter)
    os.environ["FLOW3D_PICTURES"] = str(pictures)
    printed = []
    try:
        for i, cell in enumerate(build_chapters.read_cells(chapter / "main.py")):
            if cell["kind"] != "code":
                continue
            out = Both()
            if not set(skip) & set(cell["tags"]):
                code = compile(cell["source"], f"{chapter.name} cell {i}", "exec")
                with contextlib.redirect_stdout(out):
                    exec(code, lesson.__dict__)
            printed.append(out.getvalue().rstrip())
    finally:
        os.chdir(before)
        os.environ.pop("FLOW3D_PICTURES")
        if old is not None:
            os.environ["FLOW3D_PICTURES"] = old
    return lesson.__dict__, printed


def tidy(text: str) -> str:
    """Write TEMP for a temporary folder: its long name differs on every computer."""
    return re.sub(rf"(/private)?{re.escape(tempfile.gettempdir())}/(tmp\w+/)?", "TEMP/", text)


def record(chapter: Path) -> float:
    """Run a lesson and save its outputs. Returns the seconds it took."""
    images = chapter / "expected" / "images"
    fresh = chapter / "expected" / "images.new"
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    keys = build_chapters.cell_keys(build_chapters.read_cells(chapter / "main.py"))
    start = time.time()
    _, printed = run_lesson(chapter, fresh.resolve())
    seconds = time.time() - start
    shutil.rmtree(images, ignore_errors=True)
    if any(fresh.iterdir()):
        fresh.rename(images)
    else:
        fresh.rmdir()
    machine = f"{platform.system()} {platform.machine()}, CPU only"
    parts = [
        "# Expected outputs\n\n"
        f"Recorded on {datetime.date.today()} ({machine}, {seconds / 60:.1f} minutes in total). "
        "Your numbers may differ a little.\n"
    ]
    for key, text in zip(keys, printed, strict=True):
        body = f"\n```text\n{tidy(text)}\n```\n" if text else "\nNo output.\n"
        parts.append(f"\n<!-- cell {key} -->\n{body}")
    (chapter / "expected" / "outputs.md").write_text("".join(parts), encoding="utf-8", newline="\n")
    return seconds


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="+", help="chapters such as ch04")
    parser.add_argument("--dry", action="store_true", help="run without saving anything")
    args = parser.parse_args(argv)
    for chapter in build_chapters.find_chapters(ROOT, args.ids):
        if args.dry:
            start = time.time()
            run_lesson(chapter, (chapter / "output").resolve())
            seconds = time.time() - start
        else:
            seconds = record(chapter)
        print(f"\n{chapter.name}: {seconds / 60:.1f} minutes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
