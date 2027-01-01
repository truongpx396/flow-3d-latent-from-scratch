"""Check that lessons are easy to read.

Adapted from Omni-from-Scratch (https://github.com/truongpx396/Omni-from-scratch), Apache-2.0.
Changes: the glossary rule, "just" before an instruction, and this project's file layout.

Usage:
    python tools/readability.py chapters/ch04_flow_matching docs/roadmap.md --report

| What is checked | Rules |
|---|---|
| main.py of a chapter | all rules |
| exercises.py, solutions.py | text and code rules |
| Markdown files | text rules |

Text means markdown without code, tables, formulas, headings and link targets.
Exit code 3 when a rule is broken. Needs only plain Python.
"""

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_AVERAGE = 20  # words per sentence
MAX_SENTENCE = 35
MAX_ONE_SENTENCE = 30
MAX_ANALOGY_SENTENCES = 3
RECAP_POINTS = 5
MAX_CELL_LINES = 40
MAX_LINE_WIDTH = 100
KNOWN_SHORT = {"GPU", "CPU", "AI", "ML", "API", "RAM", "GB", "MB", "OK", "TODO", "PC", "PNG"}
KNOWN_SHORT |= {"US", "CC", "BY", "II", "III", "IV", "VI", "NVIDIA", "RTX"}
KNOWN_SHORT |= {"MIT", "TRELLIS", "RMBG", "LATO", "LATTICE"}
BANNED = ("simply", "obviously", "trivially")
ORDERS = "run|use|add|call|write|open|copy|change|type|click|install|set|take|do|make|put"


@dataclass
class Problem:
    """One broken rule."""

    path: str
    rule: str
    message: str
    cell: int | None = None

    def __str__(self) -> str:
        where = f"{self.path} (cell {self.cell})" if self.cell is not None else self.path
        return f"{where}: [{self.rule}] {self.message}"


@dataclass
class Cell:
    """One cell of a lesson."""

    kind: str  # "markdown" or "code"
    lines: list[str]
    tags: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------ reading


def parse_cells(text: str) -> list[Cell]:
    """Split a percent-format file into cells. Text before the first `# %%` is ignored."""
    cells: list[Cell] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            found = re.search(r"tags=\[(.*?)\]", line)
            tags = re.findall(r'"([^"]*)"', found.group(1)) if found else []
            cells.append(Cell("markdown" if "[markdown]" in line else "code", [], tags))
        elif cells:
            cells[-1].lines.append(line)
    for cell in cells:
        while cell.lines and not cell.lines[-1].strip():
            cell.lines.pop()
        if cell.kind == "markdown":
            cell.lines = [x[2:] if x.startswith("# ") else x.lstrip("#") for x in cell.lines]
    return cells


def markdown_of(cells: list[Cell]) -> str:
    """All text cells joined."""
    return "\n\n".join("\n".join(c.lines) for c in cells if c.kind == "markdown")


def prose(lines: list[str]) -> list[str]:
    """Only the sentences: no code, tables, headings, formulas, comments or link targets."""
    out, in_code, in_math = [], False, False
    for raw in lines:
        line = raw.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if line.startswith("$$"):
            in_math = not in_math if line == "$$" else in_math
            continue
        address = re.match(r"\[[^\]]+\]: +\S+$", line)
        if in_code or in_math or address or line.startswith(("|", "#", "<")):
            out.append("")  # a table or heading ends the sentence before it
            continue
        line = re.sub(r"<[^>]+>", "", line)
        line = re.sub(r"`[^`]*`", "X", line)
        line = re.sub(r"\$[^$]+\$", "X", line)
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"https?://\S+", "LINK", line)
        out.append(re.sub(r"^>\s?", "", line))
    return out


def sentences(lines: list[str]) -> list[str]:
    """Split text into sentences. Every list item starts a new one."""
    units, current = [], []
    for line in [*lines, ""]:
        item = re.match(r"^(?:[-*+]|\d+\.)\s+", line)
        if not line or item:
            if current:
                units.append(" ".join(current))
            current = [line[item.end() :]] if item else []
        else:
            current.append(line)
    parts = [re.split(r"(?<=[.!?])\**\s+(?=[A-Z\"(*])", unit) for unit in units]
    return [p for unit in parts for p in unit if p.strip()]


def words(sentence: str) -> int:
    """Number of words, ignoring marks for bold text."""
    return len(sentence.replace("*", " ").split())


# ------------------------------------------------------------------------------ rules


def check_text(path: str, lines: list[str]) -> list[Problem]:
    """Sentence length, abbreviations and discouraging words."""
    found = sentences(prose(lines))
    counts = [words(s) for s in found]
    out = []
    if counts and sum(counts) / len(counts) > MAX_AVERAGE:
        average = sum(counts) / len(counts)
        out.append(Problem(path, "sentences", f"{average:.1f} words on average, not {MAX_AVERAGE}"))
    for count, sentence in zip(counts, found, strict=True):
        if count > MAX_SENTENCE:
            out.append(
                Problem(path, "sentences", f"{count} words, not {MAX_SENTENCE}: {sentence[:70]}...")
            )
    text = " ".join(found)
    for word in BANNED:
        if re.search(rf"\b{word}\b", text, re.IGNORECASE):
            out.append(Problem(path, "words", f"avoid '{word}': it makes readers feel slow"))
    order = re.search(rf"\bjust ({ORDERS})\b", text, re.IGNORECASE)
    if order:
        out.append(Problem(path, "words", f"remove 'just' from '{order.group(0)}'"))
    return out + check_abbreviations(path, text)


def check_abbreviations(path: str, text: str) -> list[Problem]:
    """The first use must look like `signed distance field (SDF)`."""
    out, seen = [], set()
    for match in re.finditer(r"\b([A-Z]{2,})s?\b", text):
        short = match.group(1)
        if short in KNOWN_SHORT or short in seen or short in ("X", "LINK"):
            continue
        seen.add(short)
        if text[match.start() - 1 : match.start()] != "(":
            out.append(
                Problem(path, "abbreviation", f"spell out {short} first: 'Full Name ({short})'")
            )
    return out


def check_code(path: str, cells: list[Cell]) -> list[Problem]:
    """Text before every code cell, small cells, short lines, and described functions."""
    out = []
    for i, cell in enumerate(cells):
        if cell.kind != "code":
            continue
        if i == 0 or cells[i - 1].kind != "markdown":
            out.append(Problem(path, "text-first", "explain this code in a text cell above it", i))
        if len(cell.lines) > MAX_CELL_LINES:
            out.append(
                Problem(path, "cell-size", f"{len(cell.lines)} lines, not {MAX_CELL_LINES}", i)
            )
        for n, line in enumerate(cell.lines, 1):
            if len(line) > MAX_LINE_WIDTH:
                message = f"line {n} has {len(line)} characters, not {MAX_LINE_WIDTH}"
                out.append(Problem(path, "line-width", message, i))
        out += check_docstrings(path, "\n".join(cell.lines), i)
    return out


def check_docstrings(path: str, source: str, cell: int | None) -> list[Problem]:
    """Every function says in one line what it does. Names like __init__ are exempt."""
    try:
        tree = ast.parse(source)
    except SyntaxError as problem:
        return [Problem(path, "syntax", f"this code does not run: {problem.msg}", cell)]
    return [
        Problem(path, "docstring", f"say in one line what {node.name}() does", cell)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and not (node.name.startswith("__") and node.name.endswith("__"))
        and not ast.get_docstring(node)
    ]


def check_opening_and_recap(path: str, text: str) -> list[Problem]:
    """One sentence, one analogy, and a recap of exactly five points."""
    out = []

    def label(name: str) -> str | None:
        found = re.search(rf"\*\*{name}:\*\*(.*?)(?:\n\s*\n|$)", text, re.S)
        return found.group(1) if found else None

    one, analogy = label("In one sentence"), label("Everyday analogy")
    if one is None:
        out.append(Problem(path, "opening", "add '**In one sentence:** ...'"))
    elif words(one) > MAX_ONE_SENTENCE:
        out.append(Problem(path, "opening", f"{words(one)} words, not {MAX_ONE_SENTENCE}"))
    if analogy is None:
        out.append(Problem(path, "opening", "add '**Everyday analogy:** ...'"))
    elif len(sentences(analogy.splitlines())) > MAX_ANALOGY_SENTENCES:
        message = f"the analogy has more than {MAX_ANALOGY_SENTENCES} sentences"
        out.append(Problem(path, "opening", message))
    recap = re.search(r"^## Recap\s*\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    points = re.findall(r"^\s*(?:[-*]|\d+\.)\s+\S", recap.group(1), re.M) if recap else []
    if len(points) != RECAP_POINTS:
        out.append(Problem(path, "recap", f"needs {RECAP_POINTS} points, found {len(points)}"))
    return out


# ------------------------------------------------------------------------------ glossary


def read_glossary(root: Path) -> dict[str, str]:
    """Each term of docs/glossary.md, in lower case, and the chapter that introduces it."""
    path = root / "docs" / "glossary.md"
    if not path.exists():
        return {}
    terms = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if (
            line.startswith("|")
            and len(cells) == 3
            and re.match(r"^\[(ch\d\d|app[A-Z])\]$", cells[2])
        ):
            terms[cells[0].strip("*").lower()] = cells[2].strip("[]")
    return terms


def _same_term(phrase: str, term: str) -> bool:
    """True for the term itself, its plural, and forms with a short name in brackets."""
    full = re.sub(r"\s*\([^)]*\)", "", term)
    forms = {term, full}
    forms |= {f + "s" for f in forms} | {f + "es" for f in forms}
    forms |= {f[:-1] + "ies" for f in forms if f.endswith("y")}
    if full.endswith("x"):
        forms |= {full[:-2] + "ices"}  # vertex, vertices
    return re.sub(r"\s*\([^)]*\)", "", phrase) in forms or phrase in forms


def check_terms(path: str, text: str, chapter: str, glossary: dict[str, str]) -> list[Problem]:
    """Bold words are new terms, so each is in the glossary, and each term is bold once."""
    plain = re.sub(r"```.*?```", "", text, flags=re.S)
    plain = re.sub(r"<!-- quiz -->|^#.*$", "", plain, flags=re.M)
    bold = [re.sub(r"\s+", " ", b).lower() for b in re.findall(r"\*\*([^*]+)\*\*", plain)]
    bold = [b for b in bold if not re.search(r"[.:!?,]$", b)]  # labels such as "**Try it.**"
    out = [
        Problem(path, "glossary", f"'{b}' is bold like a new term: add it to docs/glossary.md")
        for b in dict.fromkeys(bold)
        if not any(_same_term(b, term) for term in glossary)
    ]
    for term, owner in glossary.items():
        if owner == chapter and not any(_same_term(b, term) for b in bold):
            message = f"'{term}' starts in this chapter: make its first use bold"
            out.append(Problem(path, "glossary", message))
    return out


# ------------------------------------------------------------------------------ running


def check_file(path: Path, root: Path = ROOT) -> list[Problem]:
    """Every problem in one file."""
    try:
        shown = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        shown = path.as_posix()
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return check_text(shown, text.splitlines())
    cells = parse_cells(text)
    markdown = markdown_of(cells)
    out = check_text(shown, markdown.splitlines()) + check_code(shown, cells)
    if path.name == "main.py":
        chapter = path.parent.name.split("_")[0]
        out += check_opening_and_recap(shown, markdown)
        out += check_terms(shown, markdown, chapter, read_glossary(root))
    return out


def files_of(path: Path) -> list[Path]:
    """The learner's files inside a chapter folder, or the file itself."""
    if not path.is_dir():
        return [path]
    return [path / n for n in ("main.py", "exercises.py", "solutions.py") if (path / n).exists()]


def statistics(path: Path) -> str:
    """One line of numbers for --report."""
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".md":
        text = markdown_of(parse_cells(text))
    counts = [words(s) for s in sentences(prose(text.splitlines()))] or [0]
    average = sum(counts) / len(counts)
    return f"{path}: {len(counts)} sentences, {average:.1f} words each, longest {max(counts)}"


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="chapter folders or files")
    parser.add_argument("--report", action="store_true", help="also print numbers per file")
    args = parser.parse_args(argv)
    files = [f for p in args.paths for f in files_of(p)]
    found = [problem for f in files for problem in check_file(f)]
    if args.report:
        for f in files:
            print(statistics(f))
    for problem in found:
        print(problem)
    if not found:
        print(f"readability: {len(files)} files are fine")
    return 3 if found else 0


if __name__ == "__main__":
    sys.exit(main())
