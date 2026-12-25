"""Make every view of a chapter from its one source file, main.py.

Adapted from Omni-from-Scratch (https://github.com/truongpx396/Omni-from-scratch), Apache-2.0.
Changes: script.py instead of summary.py, the last-verified date and the quiz on each page, and
quiz.toml as an input.

For each chapters/*/main.py and appendix/*/main.py (Jupytext percent format) this writes:

| Output | What |
|---|---|
| main.ipynb | the notebook, without outputs |
| README.md | the page, also copied to docs/chapters/ for the website |
| script.py | cells tagged `script`, then a call to main() |
| flow3d/<path>.py | cells tagged `export=flow3d/<path>.py`, in order |

Usage:
    python tools/build_chapters.py              # write everything
    python tools/build_chapters.py ch03         # only chapter 03
    python tools/build_chapters.py --check      # exit code 3 if a generated file is out of date

Never edit generated files. Edit main.py and run this tool.
"""

import argparse
import difflib
import re
import sys
import tomllib
from pathlib import Path

import jupytext
import nbformat

ROOT = Path(__file__).resolve().parents[1]
PAGE_NOTE = "<!-- GENERATED from main.py: edit main.py, not this file -->\n"
EXPORT = "export="
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}
QUIZ_MARK = "<!-- quiz -->"


def find_chapters(root: Path, ids: list[str] | None = None) -> list[Path]:
    """Folders that have a main.py. `ids` picks some of them, such as ch03."""
    found = sorted(
        p.parent for p in [*root.glob("chapters/*/main.py"), *root.glob("appendix/*/main.py")]
    )
    if ids:
        found = [d for d in found if d.name.split("_")[0] in ids or d.name in ids]
        if not found:
            raise SystemExit(f"error: no chapter matches {', '.join(ids)}")
    return found


def read_cells(source: Path) -> list[dict]:
    """Read a percent-format file into plain cells: kind, source, tags."""
    return [
        {
            "kind": cell.cell_type,
            "source": cell.source,
            "tags": list(cell.get("metadata", {}).get("tags", [])),
        }
        for cell in jupytext.read(source, fmt="py:percent").cells
    ]


def notebook(cells: list[dict]) -> str:
    """A notebook that is the same on every computer: fixed ids and no outputs."""
    book = nbformat.v4.new_notebook()
    book.metadata = {"kernelspec": KERNEL, "language_info": {"name": "python"}}
    make = {"markdown": nbformat.v4.new_markdown_cell, "code": nbformat.v4.new_code_cell}
    for i, cell in enumerate(cells):
        meta = {"tags": cell["tags"]} if cell["tags"] else {}
        book.cells.append(make[cell["kind"]](cell["source"], id=f"cell-{i}", metadata=meta))
    return nbformat.writes(book) + "\n"


def quiz_markdown(chapter: Path) -> str:
    """The quiz as text, with every answer folded away."""
    path = chapter / "quiz.toml"
    if not path.exists():
        return ""
    letters, parts = "ABCDEFGH", []
    for i, q in enumerate(tomllib.loads(path.read_text(encoding="utf-8"))["question"], 1):
        choices = "\n".join(f"- {letters[j]}. {c}" for j, c in enumerate(q["choices"]))
        reasons = "\n".join(
            f"- {letters[j]} is {'right' if j == q['answer'] else 'wrong'}. {why}"
            for j, why in enumerate(q["why"])
        )
        parts.append(
            f"**Question {i}.** {q['ask']}\n\n{choices}\n\n"
            f"<details><summary>Show the answer</summary>\n\n{reasons}\n\n"
            f"Read again: {q['section']}.\n\n</details>"
        )
    return "\n\n".join(parts)


def verified_line(chapter: Path) -> str:
    """When the chapter was last checked, and whether it is finished."""
    path = chapter / "chapter.toml"
    if not path.exists():
        return ""
    facts = tomllib.loads(path.read_text(encoding="utf-8"))
    line = f"*Last verified: {facts.get('last_verified', 'not yet')}.*"
    if facts.get("status") != "finished":
        line += " *This chapter is a draft: it works, but no outside reader has tested it yet.*"
    return line


def add_quiz(cells: list[dict], chapter: Path) -> list[dict]:
    """Put the quiz where the lesson says `<!-- quiz -->`."""
    text = quiz_markdown(chapter)
    return [
        {**c, "source": c["source"].replace(QUIZ_MARK, text)} if c["kind"] == "markdown" else c
        for c in cells
    ]


def page(cells: list[dict], verified: str = "") -> str:
    """The lesson as one page: text as it is, code in blocks."""
    parts = []
    for cell in cells:
        if cell["kind"] == "markdown":
            parts.append(cell["source"])
        elif cell["source"].strip():
            parts.append(f"```python\n{cell['source']}\n```")
        if len(parts) == 1 and verified:
            title, _, rest = parts[0].partition("\n")
            parts[0] = f"{title}\n\n{verified}\n{rest}"
    return PAGE_NOTE + "\n\n".join(parts).rstrip() + "\n"


def script(cells: list[dict], rel: str) -> str | None:
    """Cells tagged `script` as one program. None when there are no such cells."""
    chosen = [c["source"].strip("\n") for c in cells if "script" in c["tags"]]
    if not chosen:
        return None
    note = (
        f'"""GENERATED from {rel}/main.py (cells tagged `script`): edit main.py, not this file.'
        '\n\nRun: python script.py --config configs/smoke.toml\n"""\n\n'
    )
    body = "\n\n\n".join(chosen)
    guard = '\n\n\nif __name__ == "__main__":\n    main()\n' if "def main(" in body else "\n"
    return note + body + guard


def exports(cells: list[dict], rel: str) -> dict[str, str]:
    """Library files, from cells tagged `export=flow3d/<path>.py`."""
    files: dict[str, list[str]] = {}
    for cell in cells:
        for tag in cell["tags"]:
            if tag.startswith(EXPORT):
                target = tag[len(EXPORT) :]
                if not re.fullmatch(r"flow3d/[a-z0-9_/]+\.py", target):
                    raise SystemExit(f"error: {rel} has a wrong export tag: {tag}")
                files.setdefault(target, []).append(cell["source"].strip("\n"))
    note = (
        f"# GENERATED from {rel}/main.py: edit the chapter, not this file.\n"
        f'"""Library code from {rel}. Its page explains every line."""\n\n'
    )
    return {path: note + "\n\n\n".join(parts) + "\n" for path, parts in files.items()}


def render(chapter: Path, root: Path) -> dict[Path, str]:
    """Every generated file of one chapter: path -> content."""
    rel = chapter.relative_to(root).as_posix()
    cells = read_cells(chapter / "main.py")
    shown = add_quiz(cells, chapter)
    out = {
        chapter / "main.ipynb": notebook(shown),
        chapter / "README.md": page(shown, verified_line(chapter)),
    }
    program = script(cells, rel)
    if program is not None:
        out[chapter / "script.py"] = program
    for path, text in exports(cells, rel).items():
        out[root / path] = text
    out[root / "docs" / "chapters" / f"{chapter.name}.md"] = website_page(
        out[chapter / "README.md"], rel
    )
    return out


def website_page(text: str, rel: str) -> str:
    """The same page for docs/chapters/. Links need new paths, because the folder differs."""

    def fix(match: re.Match) -> str:
        link = match.group(2)
        if re.match(r"(https?:|#|mailto:)", link):
            return match.group(0)
        if link.startswith("../../docs/"):
            return f"{match.group(1)}../{link[len('../../docs/') :]})"
        if link.startswith("../../"):
            return f"{match.group(1)}{REPOSITORY}/{link[6:]})"
        other = re.match(r"\.\./((?:ch\d\d|app[A-Z])_\w+)/(?:README\.md)?(#.*)?$", link)
        if other:
            return f"{match.group(1)}{other.group(1)}.md{other.group(2) or ''})"
        if link.startswith("expected/"):
            return f"{match.group(1)}../../{rel}/{link})"
        return f"{match.group(1)}{REPOSITORY}/{rel}/{link})"

    return re.sub(r"(\]\()([^)\s]+)\)", fix, text)


REPOSITORY = "https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main"


def render_all(root: Path, ids: list[str] | None = None) -> dict[Path, str]:
    """Render chapters. Two chapters may not write the same library file."""
    outputs: dict[Path, str] = {}
    owners: dict[Path, str] = {}
    for chapter in find_chapters(root, ids):
        for path, text in render(chapter, root).items():
            if path in owners:
                raise SystemExit(
                    f"error: {path.relative_to(root)} is written by both {owners[path]} "
                    f"and {chapter.name}"
                )
            owners[path], outputs[path] = chapter.name, text
    return outputs


def problems(outputs: dict[Path, str], root: Path) -> list[str]:
    """A short difference for every generated file that is missing or out of date."""
    found = []
    for path, expected in sorted(outputs.items()):
        rel = path.relative_to(root).as_posix()
        if not path.exists():
            found.append(f"missing: {rel}")
            continue
        actual = path.read_text(encoding="utf-8")
        if actual != expected:
            lines = difflib.unified_diff(
                actual.splitlines(), expected.splitlines(), "on disk", "from main.py", lineterm=""
            )
            found.append(f"out of date: {rel}\n" + "\n".join(list(lines)[:30]))
    return found


def orphans(root: Path) -> list[str]:
    """Generated library files whose chapter no longer exports them."""
    wanted = {p for p in render_all(root) if "flow3d" in p.parts}
    found = []
    for path in sorted((root / "flow3d").rglob("*.py")):
        first = path.read_text(encoding="utf-8")[:40]
        if first.startswith("# GENERATED from") and path not in wanted:
            found.append(f"no chapter writes {path.relative_to(root).as_posix()}: delete it")
    return found


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="chapters such as ch03 (default: all)")
    parser.add_argument("--check", action="store_true", help="write nothing, exit 3 if outdated")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    outputs = render_all(root, args.ids)
    if args.check:
        found = problems(outputs, root) + orphans(root)
        for problem in found:
            print(problem)
        if found:
            print(f"\n{len(found)} problem(s). Run: python tools/build_chapters.py")
            return 3
        print(f"build_chapters: {len(outputs)} generated files are up to date")
        return 0
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"build_chapters: wrote {len(outputs)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
