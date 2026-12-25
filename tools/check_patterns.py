"""Check that the habits in docs/patterns.md point to the right line of code (FR-053).

A link looks like [`name`](https://github.com/.../blob/main/path.py#L12). Line 12 of path.py must
contain the name. Lines move when code changes, so this command corrects the numbers:

    python tools/check_patterns.py --write
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/"
LINK = re.compile(r"\[`([^`]+)`\]\(" + re.escape(REPOSITORY) + r"([^)#]+)#L(\d+)\)")
HABITS = 10
PARTS = ("Why", "How", "See the code", "Learn it in")


def line_of(name: str, path: Path) -> int:
    """The first line that defines or sets the name, or else that contains it. 0 when missing."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    defined = [i for i, x in enumerate(lines, 1) if re.search(rf"\bdef {re.escape(name)}\b", x)]
    return next(iter(defined + [i for i, x in enumerate(lines, 1) if name in x]), 0)


def problems(root: Path) -> list[str]:
    """Missing parts, wrong lines, and chapters that are not marked as planned."""
    path = root / "docs" / "patterns.md"
    if not path.exists():
        return ["write docs/patterns.md"]
    habits = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]
    out = [] if len(habits) == HABITS else [f"describe {HABITS} habits, not {len(habits)}"]
    for habit in habits:
        title = habit.splitlines()[0]
        out += [f"{title}: add '**{p}:**'" for p in PARTS if f"**{p}:**" not in habit]
        links = LINK.findall(habit)
        if not links:
            out.append(f"{title}: link to one line of code")
        for name, file, number in links:
            right = line_of(name, root / file)
            if right == 0:
                out.append(f"{title}: {file} does not contain {name}")
            elif right != int(number):
                fix = "Run: python tools/check_patterns.py --write"
                out.append(f"{title}: {name} is in line {right}, not {number}. {fix}")
        for number, planned in re.findall(r"chapter (\d\d)( \(planned\))?", habit):
            written = bool(list((root / "chapters").glob(f"ch{number}_*/main.py")))
            if written == bool(planned):
                state = "exists now, so remove" if written else "is not written yet, so add"
                out.append(f"{title}: chapter {number} {state} '(planned)'")
    return out


def write(root: Path) -> None:
    """Correct every line number."""
    path = root / "docs" / "patterns.md"

    def fix(match: re.Match) -> str:
        """The same link with the right number."""
        name, file, _ = match.groups()
        return f"[`{name}`]({REPOSITORY}{file}#L{line_of(name, root / file)})"

    path.write_text(LINK.sub(fix, path.read_text("utf-8")), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write(ROOT)
    found = problems(ROOT)
    print("\n".join(found) or "check_patterns: every habit points to its code")
    sys.exit(3 if found else 0)
