"""Run every check of the project with one command.

Adapted from Omni-from-Scratch (https://github.com/truongpx396/Omni-from-scratch), Apache-2.0.
Changes: this project's chapter layout, and other tools/check_*.py files are found and run.

Usage:
    python tools/check_chapters.py          # everything
    python tools/check_chapters.py ch04     # the parts and style of one chapter

Exit code 3 when something is wrong. Each message says what to do.
"""

import argparse
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_chapters  # noqa: E402
import build_contents  # noqa: E402
import chapter_facts  # noqa: E402
import readability  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FILES = ("chapter.toml", "main.py", "quiz.toml", "exercises.py", "solutions.py")
FILES += ("configs/smoke.toml", "tests/test_smoke.py", "expected/outputs.md")
SECTIONS = ("What you will build", "At a glance", "Before and after", "Pitfalls", "Going bigger")
SECTIONS += ("Recap", "Quiz", "Exercises", "Further reading")
UNFILLED = "TODO(fill)"
# Written for contributors or as lists of names, so the reading rules do not fit.
NOT_LESSONS = {"docs/resources.md", "docs/targets.md"}


def chapter_folders(root: Path, ids: list[str]) -> list[Path]:
    """Chapter and appendix folders, optionally only some of them."""
    found = sorted(p for part in ("chapters", "appendix") for p in (root / part).glob("*_*/"))
    return [p for p in found if not ids or p.name in ids or p.name.split("_")[0] in ids]


def check_files(chapter: Path) -> list[str]:
    """Required files. An appendix is only a lesson, without exercises or runs."""
    needed = FILES if chapter.parent.name == "chapters" else ("chapter.toml", "main.py")
    how = {n: f"start from templates/chapter/{n}" for n in needed}
    how["expected/outputs.md"] = f"run python tools/run_chapter.py {chapter.name.split('_')[0]}"
    return [f"add {n}: {how[n]}" for n in needed if not (chapter / n).exists()]


def check_bonus(chapter: Path) -> list[str]:
    """Bonus topics say what they are, and no lesson code needs them."""
    out = []
    for page in sorted(chapter.glob("bonus/*.md")):
        if "This is a bonus topic. No later chapter needs it." not in page.read_text("utf-8"):
            name = page.relative_to(chapter).as_posix()
            out.append(f"begin {name} with 'This is a bonus topic. No later chapter needs it.'")
    path = chapter / "main.py"
    cells = build_chapters.read_cells(path) if path.exists() else []
    if any(re.search(r"\bbonus[/.]", c["source"]) for c in cells if c["kind"] == "code"):
        out.append("main.py uses a file from bonus/: move what the lesson needs into the lesson")
    return out


def check_sections(chapter: Path) -> list[str]:
    """All sections exist, in the agreed order."""
    path = chapter / "main.py"
    if not path.exists() or chapter.parent.name != "chapters":
        return []
    text = readability.markdown_of(readability.parse_cells(path.read_text(encoding="utf-8")))
    headings = re.findall(r"^## (.+?)\s*$", text, re.M)
    facts = (chapter / "chapter.toml").read_text(encoding="utf-8")
    wanted = [
        s for s in SECTIONS if s != "Before and after" or 'changes_stage = "none"' not in facts
    ]
    out = [f"add the section '## {s}' to main.py" for s in wanted if s not in headings]
    present = [h for h in headings if h in wanted]
    right = [s for s in wanted if s in present]
    if present != right:
        out.append(f"sections are out of order: {', '.join(present)}. Use: {', '.join(right)}")
    if len(set(headings) - set(SECTIONS)) == 0:
        out.append("add at least one concept section between 'At a glance' and 'Before and after'")
    return out


def check_unfilled(chapter: Path) -> list[str]:
    """No template text is left."""
    files = [p for p in chapter.rglob("*") if p.suffix in (".py", ".toml", ".md")]
    return [
        f"fill in {p.relative_to(chapter).as_posix()}: it still contains {UNFILLED}"
        for p in sorted(files)
        if UNFILLED in p.read_text(encoding="utf-8")
    ]


def check_pictures(chapter: Path) -> list[str]:
    """Every local picture exists and has a description."""
    path = chapter / "main.py"
    if not path.exists():
        return []
    out = []
    for words, target in re.findall(
        r"!\[([^\]]*)\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")
    ):
        if not target.startswith("http") and not (chapter / target).exists():
            out.append(f"picture {target} does not exist")
        if len(words.split()) < 3:
            out.append(f"describe picture {target} in a few words, for readers who cannot see it")
    return out


def check_outputs(chapter: Path) -> list[str]:
    """Every code cell has a recorded output that belongs to its current code."""
    if not (chapter / "main.py").exists():
        return []
    keys = build_chapters.cell_keys(build_chapters.read_cells(chapter / "main.py"))
    missing = set(keys) - set(build_chapters.read_outputs(chapter))
    if not missing:
        return []
    command = f"python tools/run_chapter.py {chapter.name.split('_')[0]}"
    return [f"{len(missing)} code cell(s) changed after the last recording. Run: {command}"]


def check_start(chapter: Path) -> list[str]:
    """No lesson starts its own script: in a notebook, the options would be those of Jupyter."""
    if not (chapter / "main.py").exists():
        return []
    cells = build_chapters.read_cells(chapter / "main.py")
    if not any(c["kind"] == "code" and "__main__" in c["source"] for c in cells):
        return []
    return ["remove the lines `if __name__ == ...`: tools/build_chapters.py adds them to script.py"]


def check_views(root: Path) -> list[str]:
    """Generated files match their lesson."""
    outputs = build_chapters.render_all(root)
    found = build_chapters.problems(outputs, root) + build_chapters.orphans(root)
    return [f"{p.splitlines()[0]}. Run: python tools/build_chapters.py" for p in found]


def check_docs(root: Path) -> list[str]:
    """Reading rules for hand-written pages in docs/."""
    pages = [p for p in sorted((root / "docs").glob("*.md"))]
    pages = [p for p in pages if p.relative_to(root).as_posix() not in NOT_LESSONS]
    return [str(x) for p in pages for x in readability.check_file(p, root)]


def check_prices(root: Path) -> list[str]:
    """Two prices in one text turn into a formula, on the website and in notebooks."""
    pages = [p for d in ("docs", "chapters/*", "appendix/*", "labs", "labs/*") for p in
             sorted(root.glob(f"{d}/*.md"))]  # fmt: skip
    found = []
    for path in pages:
        text = re.sub(
            r"^```.*?^```|`[^`\n]*`", "", path.read_text(encoding="utf-8"), flags=re.M | re.S
        )
        for line in text.splitlines():
            parts = line.split("|") if line.startswith("|") else [line]
            if any("US$" in p and len(re.findall(r"(?<!\\)\$", p)) > 1 for p in parts):
                name = path.relative_to(root).as_posix()
                found.append(f"{name}: write prices as US\\$ in: {line[:60]}")
    return found


def check_folded(root: Path) -> list[str]:
    """Folded text on a website page needs a mark, or its lists and links stay raw text."""
    pages = [p for p in sorted((root / "docs").glob("*.md")) if "<details>" in p.read_text("utf-8")]
    return [f'{p.relative_to(root).as_posix()}: write <details markdown="1">' for p in pages]


def check_menu(root: Path) -> list[str]:
    """Every chapter, refresher and lab is in the menu of the website."""
    menu = root / "zensical.toml"
    if not menu.exists():
        return []
    entries = menu.read_text(encoding="utf-8")
    lessons = [*root.glob("chapters/ch*/main.py"), *root.glob("appendix/*/main.py")]
    pages = [p.parent.name for p in [*lessons, *root.glob("labs/lab*/README.md")]]
    return [
        f'zensical.toml: add "chapters/{name}.md" to nav'
        for name in sorted(pages)
        if f'"chapters/{name}.md"' not in entries
    ]


def other_checks(root: Path) -> dict[str, list[str]]:
    """Every tools/check_*.py with a function problems(root) -> list of messages."""
    out = {}
    for path in sorted((root / "tools").glob("check_*.py")):
        if path.stem == "check_chapters":
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
        out[path.stem] = module.problems(root)
    return out


def problems(root: Path, ids: list[str] | None = None) -> list[str]:
    """Every problem in the project, or in some chapters."""
    found = []
    owners = chapter_facts.check_ownership(chapter_folders(root, []), root)
    for chapter in chapter_folders(root, ids or []):
        name = chapter.relative_to(root).as_posix()
        own = check_files(chapter) + owners.get(chapter, [])
        if (chapter / "chapter.toml").exists():
            facts = tomllib.loads((chapter / "chapter.toml").read_text(encoding="utf-8"))
            own += [f"chapter.toml: {p}" for p in chapter_facts.check_facts(chapter, facts, root)]
            own += check_sections(chapter)
        own += check_unfilled(chapter) + check_pictures(chapter) + check_outputs(chapter)
        own += check_start(chapter)
        own += check_bonus(chapter)
        found += [f"{name}: {p}" for p in own]
        for path in [*readability.files_of(chapter), *sorted(chapter.glob("bonus/*.md"))]:
            found += [str(p) for p in readability.check_file(path, root)]
    if ids:
        return found
    found += check_views(root) + check_docs(root) + build_contents.problems(root)
    found += check_menu(root) + check_prices(root) + check_folded(root)
    for name, messages in other_checks(root).items():
        found += [f"{name}: {m}" for m in messages]
    return found


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="chapters such as ch04 (default: everything)")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    found = problems(root, args.ids)
    for problem in found:
        print(problem)
    if found:
        print(f"\n{len(found)} problem(s)")
        return 3
    print(f"check_chapters: {len(chapter_folders(root, args.ids))} chapters are fine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
