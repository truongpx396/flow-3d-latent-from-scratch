"""The menu of every lesson and exercise notebook: where to go from here.

A notebook in Google Colab or Kaggle stands alone. Without a menu, the way to the next chapter
leads back through GitHub. Titles come from each chapter.toml, and the names of the parts from
curriculum/chapters.toml. So there is no second list to keep up to date.

tools/build_chapters.py puts the menu into the notebooks. The pages on GitHub do not get one.
"""

import itertools
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT = "truongpx396/flow-3d-latent-from-scratch"
GITHUB = f"https://github.com/{PROJECT}/blob/main"
COLAB = f"https://colab.research.google.com/github/{PROJECT}/blob/main"
KAGGLE = f"https://www.kaggle.com/kernels/welcome?src={GITHUB}"
NEW_MACHINE = (
    "These links open Google Colab or Kaggle. Each notebook starts on a new, empty machine, so "
    "run its first code cell again. Free Colab gives you one session at a time. Before you go on, "
    "choose *Runtime > Disconnect and delete runtime*. On your own computer, open the notebook in "
    "the folder of the chapter instead."
)
KEEP = (
    "**Keep your answers:** in Colab, choose *File > Save a copy in Drive* before you start. "
    "Otherwise, they are gone when you close this page."
)
STUCK = "**Stuck?** Open the hint of the task first, and the [worked solutions]({}) second."


@dataclass(frozen=True)
class Lesson:
    """One chapter or appendix, as the menu shows it."""

    folder: str  # such as chapters/ch04_flow_matching
    part: str
    title: str
    exercises: bool

    @property
    def number(self) -> str:
        """04 for a chapter, A for an appendix."""
        return self.folder.split("/")[-1].split("_")[0].removeprefix("ch")

    @property
    def short(self) -> str:
        """Ch 04, or Appendix A."""
        return f"{'Ch' if self.folder.startswith('chapters/') else 'Appendix'} {self.number}"

    @property
    def name(self) -> str:
        """Ch 04: Flow Matching from Scratch."""
        return f"{self.short}: {self.title}"


def find_lessons(root: Path) -> list[Lesson]:
    """All lessons in reading order: the chapters, then the appendices."""
    found = []
    for path in [*sorted(root.glob("chapters/*/")), *sorted(root.glob("appendix/*/"))]:
        if (path / "main.py").exists() and (path / "chapter.toml").exists():
            facts = tomllib.loads((path / "chapter.toml").read_text(encoding="utf-8"))
            folder = path.relative_to(root).as_posix()
            tasks = (path / "exercises.py").exists()
            found.append(Lesson(folder, facts["part"], facts["title"], tasks))
    return found


def part_names(root: Path) -> dict[str, str]:
    """The heading of each part, such as "Part II: The generative core"."""
    path = root / "curriculum" / "chapters.toml"
    plan = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    names = {p["id"]: f"Part {p['id']}: {p['title']}" for p in plan.get("part", [])}
    return {**names, "appendix": "Appendices"}


def link(words: str, notebook: str) -> str:
    """A link to Colab, with a small one to Kaggle behind it."""
    return f"[{words}]({COLAB}/{notebook}) ([Kaggle]({KAGGLE}/{notebook}))"


def steps(lessons: list[Lesson], here: Lesson, in_exercises: bool) -> str:
    """One line: the chapter before, this one, the next one, and the exercises."""
    kind = here.folder.split("/")[0]
    row = [x for x in lessons if x.folder.split("/")[0] == kind]  # the last chapter is the end
    place = row.index(here)
    lesson = f"{here.folder}/main.ipynb"
    parts = []
    if in_exercises:
        parts += [f"← Back to {link(here.name, lesson)}", "**Exercises**"]
    else:
        if place > 0:
            parts.append(f"← {link(row[place - 1].short, f'{row[place - 1].folder}/main.ipynb')}")
        parts.append(f"**{here.name}**")
        if here.exercises:
            parts.append(link("Exercises", f"{here.folder}/exercises.ipynb"))
    if place + 1 < len(row):
        parts.append(f"{link(row[place + 1].short, f'{row[place + 1].folder}/main.ipynb')} →")
    return " · ".join(parts)


def all_lessons(root: Path, lessons: list[Lesson], here: Lesson, in_exercises: bool) -> str:
    """The folded list of all lessons, by part. This one is in bold."""
    names, lines = part_names(root), []
    for part, group in itertools.groupby(lessons, key=lambda x: x.part):
        lines += ["", f"**{names.get(part, f'Part {part}')}**", ""]
        for lesson in group:
            words = f"{lesson.number} {lesson.title}"
            entry = link(words, f"{lesson.folder}/main.ipynb")
            if lesson == here:
                entry = f"**{entry}**" if in_exercises else f"**{words}** (you are here)"
            lines.append(f"- {entry}")
    body = "\n".join(lines)
    return f"<details><summary>All chapters</summary>\n{body}\n\n{NEW_MACHINE}\n\n</details>"


def with_menu(cells: list[dict], root: Path, folder: str, in_exercises: bool = False) -> list[dict]:
    """The cells with the whole menu under the title, and the line of steps at the end."""
    lessons = find_lessons(root)
    here = next((x for x in lessons if x.folder == folder), None)
    if here is None or not cells or cells[0]["kind"] != "markdown":
        return cells  # a new chapter without its facts or its title
    line = steps(lessons, here, in_exercises)
    title, _, rest = cells[0]["source"].partition("\n")
    menu = [title, line, all_lessons(root, lessons, here, in_exercises)]
    menu += [KEEP, STUCK.format(f"{GITHUB}/{folder}/solutions.py")] if in_exercises else []
    top = {**cells[0], "source": "\n\n".join([*menu, rest.strip("\n")]).rstrip()}
    end = {"id": "menu", "kind": "markdown", "source": line, "tags": []}
    return [top, *cells[1:], end]
