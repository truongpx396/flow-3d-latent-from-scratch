"""Make every view of a chapter from its one source file, main.py.

Adapted from Omni-from-Scratch (https://github.com/truongpx396/Omni-from-scratch), Apache-2.0.
Changes: script.py instead of summary.py, and pages that also show the last-verified date, the
facts from chapter.toml, the quiz, and the recorded outputs.

For each chapters/*/main.py and appendix/*/main.py (Jupytext percent format) this writes:

| Output | What |
|---|---|
| main.ipynb | the notebook, without outputs, with a menu from tools/notebook_menu.py |
| exercises.ipynb | the tasks of exercises.py as a notebook, with the same menu |
| README.md | the page, with outputs recorded by tools/run_chapter.py |
| script.py | cells tagged `script`, then a call to main() |
| flow3d/<path>.py | cells tagged `export=flow3d/<path>.py`, in order |

It also makes cloud/run.ipynb from cloud/run.py.

Usage:
    python tools/build_chapters.py              # write everything
    python tools/build_chapters.py ch03         # only chapter 03
    python tools/build_chapters.py --check      # exit code 3 if a generated file is out of date
    python tools/build_chapters.py --site       # also write docs/chapters/ for the website

Never edit generated files. Edit main.py or exercises.py and run this tool.
"""

import argparse
import difflib
import hashlib
import itertools
import re
import shutil
import sys
import tomllib
from pathlib import Path

import jupytext
import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_times import small_run  # noqa: E402
from notebook_menu import PROJECT, with_menu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE_NOTE = "<!-- GENERATED from main.py: edit main.py, not this file -->\n"
EXPORT = "export="
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}
QUIZ_MARK, FACTS_MARK = "<!-- quiz -->", "<!-- facts -->"
REPOSITORY = f"https://github.com/{PROJECT}/blob/main"
# The first code cell of every lesson's notebook. Those services have PyTorch, but not our project.
CLOUD_CELL = """\
# On Google Colab and Kaggle, this cell gets the project. On your own computer, it does nothing.
import os
import subprocess
import sys

if "COLAB_RELEASE_TAG" in os.environ or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
    source, version = "https://github.com/PROJECT.git", "main"
    project = "/content/flow3d" if os.path.isdir("/content") else "/tmp/flow3d"
    if not os.path.exists(project):
        get = ["git", "clone", "--quiet", "--depth", "1", "--branch", version, source, project]
        subprocess.run(get, check=True)
        install = [sys.executable, "-m", "pip", "install", "--quiet", "trimesh", "tomli-w"]
        subprocess.run(install, check=True)
    os.chdir(f"{project}/FOLDER")
    sys.path.insert(0, project)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["FLOW3D_DEVICE"] = device  # a graphics card makes the small runs much faster
    print("The project is ready. Training uses:", device)"""
NO_CARD = 'print("The project is ready. This lesson needs no graphics card.")'
# What exercises.py says about running it, and what its notebook says instead.
IN_A_NOTEBOOK = {
    "Then run `python exercises.py` in this folder. It tells": (
        "Then run its cell, and the last code cell of this notebook. That one tells"
    ),
    "Run this file to see your progress.": "Run this cell to see your progress.",
}
TRACK_NAMES = {
    "laptop": "Laptop",
    "single_gpu": "Single-GPU",
    "scale_up": "Scale-up",
    "practitioner": "Practitioner",
}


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


def uses_card(cells: list[dict]) -> bool:
    """Does a lesson train with our pipeline? Only the pipeline goes to a graphics card."""
    for cell in cells:
        other = {"script", "long"} & set(cell["tags"]) or any("export" in t for t in cell["tags"])
        if cell["kind"] == "code" and not other:
            if re.search(r"\bPipeline\((?![^\n]*\"cpu\")", cell["source"]):
                return True
    return False


def with_cloud_cell(cells: list[dict], rel: str) -> list[dict]:
    """The lesson with the cell for cloud computers in front of its first code cell."""
    first = next((i for i, c in enumerate(cells) if c["kind"] == "code"), len(cells))
    source = CLOUD_CELL.replace("PROJECT", PROJECT).replace("FOLDER", rel)
    if not uses_card(cells):
        lines = source.split("\n")
        source = "\n".join([*lines[:-1], f"    {NO_CARD}"])
    return [
        *cells[:first],
        {"id": "cloud", "kind": "code", "source": source, "tags": []},
        *cells[first:],
    ]


def notebook(cells: list[dict]) -> str:
    """A notebook that is the same on every computer: fixed ids and no outputs."""
    book = nbformat.v4.new_notebook()
    book.metadata = {"kernelspec": KERNEL, "language_info": {"name": "python"}}
    make = {"markdown": nbformat.v4.new_markdown_cell, "code": nbformat.v4.new_code_cell}
    numbers = itertools.count()
    for cell in cells:
        meta = {"tags": cell["tags"]} if cell["tags"] else {}
        name = cell.get("id") or f"cell-{next(numbers)}"
        book.cells.append(make[cell["kind"]](cell["source"], id=name, metadata=meta))
    return nbformat.writes(book) + "\n"


def exercise_cells(path: Path) -> list[dict]:
    """The tasks, with the words that fit a notebook."""
    cells = read_cells(path)
    for cell in cells:
        if cell["kind"] == "markdown":
            for old, new in IN_A_NOTEBOOK.items():
                cell["source"] = cell["source"].replace(old, new)
    return cells


def anchor(heading: str) -> str:
    """The link to a heading: small letters, no punctuation, and a dash for each space."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-")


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
            f"Read again: [{q['section']}](#{anchor(q['section'])}).\n\n</details>"
        )
    return "\n\n".join(parts)


def verified_line(chapter: Path, rel: str) -> str:
    """When the chapter was last checked, whether it is finished, and where to run it."""
    path = chapter / "chapter.toml"
    if not path.exists():
        return ""
    facts = tomllib.loads(path.read_text(encoding="utf-8"))
    line = f"*Last verified: {facts.get('last_verified', 'not yet')}.*"
    if facts.get("status") != "finished":
        line += " *This chapter is a draft: it works, but no outside reader has tested it yet.*"
    colab = f"https://colab.research.google.com/github/{PROJECT}/blob/main/{rel}/main.ipynb"
    return f"{line}\n\n[Run this lesson in Google Colab]({colab}), or on your own computer."


def minutes(count: float) -> str:
    """1 minute, 2 minutes."""
    return f"{count:g} minute" if count == 1 else f"{count:g} minutes"


def study_rows(facts: dict, chapter: Path) -> list[tuple[str, str]]:
    """Time in Google Colab, and time with the exercises. Refreshers have neither."""
    if "study_hours" not in facts:
        return []
    small, full = (f"{facts['study_hours'][k]:g}" for k in ("small", "full"))
    t4 = small_run(chapter.parents[1], facts["id"]).get("t4")
    study = f"about {small} hours"
    if full != small:
        study += f", or {full} hours with the full-size work on a graphics card"
    return [
        ("In Google Colab", f"{t4} minutes, measured with a T4" if t4 else "not measured yet"),
        ("With the exercises", f"{study} (estimate)"),
    ]


def facts_table(chapter: Path) -> str:
    """What the learner needs to know before starting, from chapter.toml."""
    path = chapter / "chapter.toml"
    if not path.exists():
        return ""
    f = tomllib.loads(path.read_text(encoding="utf-8"))
    run = f["smoke"]
    before = ", ".join(
        f"chapter {c[2:]}" if c.startswith("ch") else f"appendix {c[3:]}"
        for c in f["needs_chapters"]
    )
    tracks = ", ".join(f"{TRACK_NAMES[k]} ({v})" for k, v in f["tracks"].items())
    cost = "nothing, it runs on your own computer"
    rows = [
        ("Read first", before or "nothing"),
        ("Reading time", f"about {f['reading_minutes']} minutes"),
        ("Computing time", f"about {minutes(run['minutes'])} on a laptop without a GPU"),
        *study_rows(f, chapter),
        ("Memory and disk", f"{run['memory_gb']:g} GB and {run['disk_gb']:g} GB"),
        ("Cost", cost),
        ("Tracks", tracks),
    ]
    goals = "\n".join(f"- {g}" for g in f["goals"])
    table = "\n".join(f"| {a} | {b} |" for a, b in rows)
    return f"After this chapter you can:\n\n{goals}\n\n| | |\n|---|---|\n{table}"  # fmt: skip


def fill(cells: list[dict], chapter: Path) -> list[dict]:
    """Put the facts and the quiz where the lesson asks for them."""
    makers = {QUIZ_MARK: quiz_markdown, FACTS_MARK: facts_table}
    out = []
    for cell in cells:
        text = cell["source"]
        if cell["kind"] == "markdown":
            for mark, make in makers.items():
                if mark in text:
                    text = text.replace(mark, make(chapter))
        out.append({**cell, "source": text})
    return out


def cell_keys(cells: list[dict]) -> list[str]:
    """One key per code cell. It changes when this cell or any code above it changes."""
    digest, keys = hashlib.sha256(), []
    for cell in cells:
        if cell["kind"] == "code":
            digest.update(cell["source"].strip().encode() + b"\0")
            keys.append(digest.hexdigest()[:12])
    return keys


def read_outputs(chapter: Path) -> dict[str, str]:
    """Recorded output of every code cell, by key."""
    path = chapter / "expected" / "outputs.md"
    if not path.exists():
        return {}
    parts = re.split(r"<!-- cell ([0-9a-f]{12}) -->\n", path.read_text(encoding="utf-8"))
    found = {}
    for key, body in zip(parts[1::2], parts[2::2], strict=True):
        text = re.search(r"```text\n(.*?)\n```", body, re.S)
        found[key] = text.group(1) if text else ""
    return found


def output_markdown(text: str) -> str:
    """Recorded output as the reader sees it: text in a block, pictures as pictures."""
    parts, plain = [], []

    def flush() -> None:
        if "\n".join(plain).strip():
            parts.append("Expected output:\n\n```text\n" + "\n".join(plain) + "\n```")
        plain.clear()

    for line in text.splitlines():
        found = re.match(r"\[(picture|3D shape)\] (\S+)\.(?:png|glb): (.*)", line)
        if not found:
            plain.append(line)
            continue
        flush()
        kind, name, words = found.groups()
        image = f"![{words}](expected/images/{name}.png)"
        if kind == "3D shape":
            image = f"[{image}](expected/images/{name}.glb)"
        parts.append(image)
    flush()
    return "\n\n".join(parts)


def page(cells: list[dict], verified: str = "", outputs: dict[str, str] | None = None) -> str:
    """The lesson as one page: text as it is, code in blocks, each followed by its output."""
    parts, keys = [], iter(cell_keys(cells))
    for cell in cells:
        if cell["kind"] == "markdown":
            parts.append(cell["source"])
        else:
            key = next(keys)
            if not cell["source"].strip():
                continue
            parts.append(f"```python\n{cell['source']}\n```")
            shown = output_markdown((outputs or {}).get(key, ""))
            if shown:
                parts.append(shown)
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
    shown = fill(cells, chapter)
    out = {
        chapter / "main.ipynb": notebook(with_menu(with_cloud_cell(shown, rel), root, rel)),
        chapter / "README.md": page(shown, verified_line(chapter, rel), read_outputs(chapter)),
    }
    tasks = chapter / "exercises.py"
    if tasks.exists():
        lesson = with_cloud_cell(exercise_cells(tasks), rel)
        out[chapter / "exercises.ipynb"] = notebook(with_menu(lesson, root, rel, True))
    program = script(cells, rel)
    if program is not None:
        out[chapter / "script.py"] = program
    for path, text in exports(cells, rel).items():
        out[root / path] = text
    return out


def website_page(text: str, rel: str) -> str:
    """The page for docs/chapters/. Links change with the folder, and 3D shapes can be turned."""
    name = rel.split("/")[-1]

    def shape(match: re.Match) -> str:
        words, picture, model = (match.group(i) for i in (1, 2, 3))
        return (
            f'<model-viewer src="{name}/{Path(model).name}" poster="{name}/{Path(picture).name}" '
            f'alt="{words}" camera-controls auto-rotate shadow-intensity="0.6"></model-viewer>'
        )

    def fix(match: re.Match) -> str:
        link = match.group(2)
        if re.match(r"(https?:|#|mailto:)", link):
            return match.group(0)
        other = re.match(
            r"(?:\.\./)*(?:(?:chapters|appendix|labs)/)?((?:ch\d\d|lab\d|[A-Z])_\w+|gallery)/"
            r"(?:README\.md)?(#.*)?$",
            link,
        )
        if other:
            new = f"{other.group(1)}.md{other.group(2) or ''}"
        elif link == "../../labs/README.md":
            new = "labs.md"
        elif link.startswith("../../docs/"):
            new = "../" + link[len("../../docs/") :]
        elif link.startswith("../../"):
            new = f"{REPOSITORY}/{link[6:]}"
        elif re.match(r"(expected/)?images/", link):
            new = f"{name}/{Path(link).name}"
        else:
            new = f"{REPOSITORY}/{rel}/{link}"
        return f"{match.group(1)}{new})"  # fmt: skip

    text = re.sub(r"\[!\[([^\]]*)\]\((\S+?)\)\]\((\S+?\.glb)\)", shape, text)
    text = text.replace("<details>", '<details markdown="1">')  # else lists inside stay raw text
    return re.sub(r"(\]\()([^)\s]+)\)", fix, text)


def write_site(root: Path) -> int:
    """Write docs/chapters/ with all pages and pictures. It is for the website, never saved."""
    target = root / "docs" / "chapters"
    chapters = find_chapters(root)
    target.mkdir(parents=True, exist_ok=True)
    viewer = root / "flow3d/cli/assets/model-viewer-umd.min.js"
    if viewer.exists():
        shutil.copy(viewer, target / "model-viewer.js")
    for chapter in chapters:
        rel = chapter.relative_to(root).as_posix()
        text = render(chapter, root)[chapter / "README.md"]
        media = target / chapter.name
        media.mkdir(parents=True, exist_ok=True)
        (target / f"{chapter.name}.md").write_text(website_page(text, rel), encoding="utf-8")
        for folder in ("images", "expected/images"):
            for path in (chapter / folder).glob("*.*"):
                shutil.copy(path, media / path.name)
    others = [p for p in (root / "gallery", root / "labs", *sorted(root.glob("labs/lab*_*/")))
              if (p / "README.md").exists()]  # fmt: skip
    for folder in others:
        text = (folder / "README.md").read_text(encoding="utf-8")
        rel = folder.relative_to(root).as_posix()
        (target / f"{folder.name}.md").write_text(website_page(text, rel), encoding="utf-8")
        for path in (folder / "images").glob("*.*"):
            (target / folder.name).mkdir(exist_ok=True)
            shutil.copy(path, target / folder.name / path.name)
    return len(chapters) + len(others)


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
    cloud = root / "cloud" / "run.py"
    if not ids and cloud.exists():  # the notebook for free cloud computers
        outputs[cloud.with_suffix(".ipynb")] = notebook(read_cells(cloud))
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
    parser.add_argument("--site", action="store_true", help="also write docs/chapters/")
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
    if args.site:
        print(f"build_chapters: wrote {write_site(root)} website pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
