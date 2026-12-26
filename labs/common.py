"""Loading, running and checking the debugging labs (data model, section 10).

A lab folder labs/labN_slug/ holds:

| File | What |
|---|---|
| lab.toml | the symptom, the guiding questions, and the fault, which the page hides at the end |
| broken.py | a small part of the project with one planted fault. The learner repairs it |
| fixed.py | the same file without the fault |
| run.py | `experiment(code, keep)` uses that part, and `check(result)` fails until it is right |
| README.md, images/symptom.png | made by this file |

Learners:       python labs/lab0_first_win/run.py
Contributors:   python labs/common.py [--pictures]     write the pages, and the first pictures
"""

import argparse
import difflib
import importlib.util
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("0", "I", "II", "III", "IV", "V", "VI")
FILES = ("lab.toml", "broken.py", "fixed.py", "run.py", "README.md", "images/symptom.png")
TEXTS = ("title", "part", "symptom", "picture", "fault", "fix")
NOTE = "<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->\n"


@dataclass
class Step:
    """One guiding question, and a hint for those who are stuck."""

    ask: str
    hint: str


@dataclass
class DebuggingLab:
    """One model with one planted fault."""

    folder: Path
    title: str
    part: str
    chapters: list[str]
    minutes: float
    symptom: str
    picture: str  # what the first picture shows, in words
    steps: list[Step]
    fault: str
    fix: str

    @property
    def id(self) -> str:
        """Such as lab2."""
        return self.folder.name.split("_")[0]

    def code(self, name: str = "broken.py") -> ModuleType:
        """The learner's file as a module. It is read again each time."""
        return load_file(self.folder / name)

    def check(self, code: ModuleType, keep: Path | None = None) -> tuple[bool, str, dict]:
        """Run the experiment with this code. Returns right or wrong, a message and the result.

        Trained parts that do not depend on the learner's code may be kept in the folder `keep`.
        """
        run = load_file(self.folder / "run.py")
        result = run.experiment(code, keep or self.folder / "output")
        try:
            run.check(result)
        except AssertionError as problem:
            return False, str(problem), result
        return True, "", result


def load_file(path: Path) -> ModuleType:
    """Import one Python file by its path, without remembering an older version."""
    spec = importlib.util.spec_from_file_location(f"{path.parent.name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    # A saved copy could be older than an edit made within the same second, so none is used.
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


def folders(root: Path = ROOT) -> list[Path]:
    """All lab folders."""
    return sorted(p for p in (root / "labs").glob("lab*_*/"))


def load(folder: Path) -> DebuggingLab:
    """Read lab.toml."""
    facts = tomllib.loads((folder / "lab.toml").read_text(encoding="utf-8"))
    steps = [Step(s["ask"], s["hint"]) for s in facts.pop("step")]
    return DebuggingLab(folder=folder, steps=steps, **facts)


# ------------------------------------------------------------------------------ for learners


def main(folder: Path, argv: list[str] | None = None) -> int:
    """What run.py does: run the experiment, save a picture, and say whether the fault is gone."""
    lab = load(folder)
    if hasattr(sys.stdout, "reconfigure"):  # some terminals cannot show every sign
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=f"{lab.id}: {lab.title}")
    parser.add_argument("--answer", action="store_true", help="run the repaired version instead")
    args = parser.parse_args(argv)
    name = "fixed.py" if args.answer else "broken.py"
    where = folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder
    print(f"{lab.id}: {lab.title}. This runs {name}.")
    right, message, result = lab.check(lab.code(name))
    for what, number in result["numbers"].items():
        print(f"  {what}: {number}")
    picture = folder / "output" / "result.png"
    picture.parent.mkdir(exist_ok=True)
    result["picture"].save(picture)
    print(f"  picture: {(where / 'output' / 'result.png').as_posix()}")
    if not right:
        print(f"\nCHECK FAILED. {message}")
        print(f"Next: answer the questions in {(where / 'README.md').as_posix()}, one by one.")
        return 3
    print(f"\nCHECK PASSED.\n\nThe fault: {plain(lab.fault)}\nThe repair: {plain(lab.fix)}")
    return 0


def plain(text: str) -> str:
    """Text for the terminal, without link targets and marks."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return " ".join(text.replace("`", "").replace("**", "").replace("−", "-").split())


# ------------------------------------------------------------------------------ the page


def difference(folder: Path) -> list[str]:
    """The changed lines between broken.py and fixed.py, below the first line of each."""
    names = ("broken.py", "fixed.py")
    a, b = ((folder / n).read_text(encoding="utf-8").splitlines()[1:] for n in names)
    return [x for x in difflib.unified_diff(a, b, lineterm="", n=0) if x[:3] not in ("---", "+++")]


def chapter_link(chapter: str, root: Path) -> str:
    """A link to a chapter page, from a lab folder."""
    found = sorted((root / "chapters").glob(f"{chapter}_*/"))
    if not found:
        return f"chapter {chapter[2:]}"
    return f"[chapter {chapter[2:]}](../../chapters/{found[0].name}/README.md)"


def page(lab: DebuggingLab, root: Path = ROOT) -> str:
    """The lab as one page. The fault is folded away at the end."""
    here = f"labs/{lab.folder.name}"
    links = [chapter_link(c, root) for c in lab.chapters]
    needs = " and ".join([", ".join(links[:-1]), links[-1]]) if len(links) > 1 else links[0]
    steps = "\n\n".join(
        f"**{i}.** {s.ask.strip()}\n\n"
        f"<details><summary>Hint</summary>\n\n{s.hint.strip()}\n\n</details>"
        for i, s in enumerate(lab.steps, 1)
    )
    seconds = round(lab.minutes * 60)
    time = f"{seconds} seconds" if seconds < 60 else f"{lab.minutes:g} minute{'' if lab.minutes == 1 else 's'}"
    changed = "\n".join(line for line in difference(lab.folder) if not line.startswith("@@"))
    return f"""{NOTE}# Lab {lab.id[3:]}: {lab.title}

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need {needs}. The first run takes about {time} on a laptop.*

## What you see

{lab.symptom.strip()}

![{lab.picture}](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python {here}/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `{here}/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

{steps}

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore {here}/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

{lab.fault.strip()}

{lab.fix.strip()}

```diff
{changed}
```

</details>
"""


# ------------------------------------------------------------------------------ for contributors


def problems(root: Path = ROOT) -> list[str]:
    """Labs with missing parts, more than one fault, or an old page, and parts without a lab."""
    out, covered = [], set()
    for number, folder in enumerate(folders(root)):
        name = folder.relative_to(root).as_posix()
        missing = [f"add {f}" for f in FILES if not (folder / f).exists()]
        if missing:
            out += [f"{name}: {m}" for m in missing]
            continue
        try:
            lab = load(folder)
        except (KeyError, TypeError) as problem:
            out.append(f"{name}: lab.toml has a missing or unknown entry: {problem}")
            continue
        covered.add(lab.part)
        found = check_facts(lab, root)
        if lab.id != f"lab{number}":
            found.append(f"labs are numbered without gaps, so this should be lab{number}")
        if (folder / "README.md").read_text(encoding="utf-8") != page(lab, root):
            found.append("README.md is out of date. Run: python labs/common.py")
        out += [f"{name}: {p}" for p in found]
    for path in sorted((root / "chapters").glob("ch*_*/chapter.toml")):
        part = str(tomllib.loads(path.read_text(encoding="utf-8")).get("part"))
        if part not in covered:
            covered.add(part)
            out.append(f"part {part} has a chapter ({path.parent.name}) but no lab")
    return out


def check_facts(lab: DebuggingLab, root: Path) -> list[str]:
    """Problems of one lab, apart from its page."""
    out = [f"lab.toml: fill in {t}" for t in TEXTS if not str(getattr(lab, t)).strip()]
    if lab.part not in PARTS:
        out.append(f"lab.toml: part must be one of {', '.join(PARTS)}")
    out += [
        f"lab.toml: there is no chapter {c}"
        for c in lab.chapters
        if not list((root / "chapters").glob(f"{c}_*/"))
    ]
    if len(lab.steps) < 3:
        out.append("lab.toml: write at least 3 guiding questions")
    for i, step in enumerate(lab.steps, 1):
        if "?" not in step.ask:
            out.append(f"lab.toml: step {i} must ask a question, not give an answer")
        if not step.hint.strip():
            out.append(f"lab.toml: step {i} needs a hint")
    changes = [line for line in difference(lab.folder) if line.startswith("@@")]
    if len(changes) != 1:
        out.append(f"broken.py and fixed.py differ in {len(changes)} places. Plant one fault")
    return out


def write(pictures: bool = False, root: Path = ROOT) -> None:
    """Write every page. With `pictures`, also run every broken version and save what it shows."""
    for folder in folders(root):
        lab = load(folder)
        if pictures:
            right, _, result = lab.check(lab.code("broken.py"))
            if right:
                raise SystemExit(f"error: {folder.name}/broken.py is not broken. Restore it first")
            (folder / "images").mkdir(exist_ok=True)
            result["picture"].quantize(128, dither=0).save(folder / "images" / "symptom.png")
        (folder / "README.md").write_text(page(lab, root), encoding="utf-8", newline="\n")
        print(f"labs: wrote {folder.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the lab pages")
    parser.add_argument("--pictures", action="store_true", help="also make the first pictures")
    write(parser.parse_args().pictures)
    sys.exit(0)
