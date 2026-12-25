"""Check quizzes and exercises (data model, section 9).

| Part | Rules |
|---|---|
| Quiz | 5 questions, 3 or 4 answers, one reason for each, and a section that exists |
| Exercises | numbered ids, a known level, a hint, a worked solution, and an automatic check |

python tools/check_chapters.py runs this together with every other check.
"""

import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readability  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("warm-up", "core", "stretch")
QUESTIONS = 5
FIELDS = ("ask", "choices", "answer", "why", "section")
LETTERS = "ABCD"


@dataclass
class QuizQuestion:
    """One question. `correct` counts from 0, and `why` holds one reason for each answer."""

    question: str
    answers: list[str]
    correct: int
    why: list[str]
    section: str


@dataclass
class Exercise:
    """One task from exercises.py."""

    id: str
    level: str
    hint: bool
    solution: bool
    check: bool


def text_of(path: Path) -> str:
    """The markdown inside a lesson file."""
    return readability.markdown_of(readability.parse_cells(path.read_text(encoding="utf-8")))


def check_question(q: QuizQuestion, headings: list[str]) -> list[str]:
    """Problems of one quiz question."""
    out = []
    if not 3 <= len(q.answers) <= 4:
        out.append(f"give 3 or 4 answers, not {len(q.answers)}")
    if len(set(q.answers)) != len(q.answers):
        out.append("two answers are the same")
    if not 0 <= q.correct < len(q.answers):
        out.append(f"answer {q.correct} does not exist. Count from 0")
    if len(q.why) != len(q.answers) or not all(w.strip() for w in q.why):
        out.append("write one reason for each answer, also for the right one")
    if q.section not in headings:
        out.append(f"section '{q.section}' is not a heading in main.py")
    return out


def check_quiz(chapter: Path) -> list[str]:
    """Problems of quiz.toml."""
    rows = tomllib.loads((chapter / "quiz.toml").read_text(encoding="utf-8")).get("question", [])
    headings = re.findall(r"^#{2,3} (.+?)\s*$", text_of(chapter / "main.py"), re.M)
    out = [] if len(rows) == QUESTIONS else [f"write {QUESTIONS} questions, not {len(rows)}"]
    right = []
    for number, row in enumerate(rows, 1):
        missing = [f for f in FIELDS if f not in row]
        if missing:
            out.append(f"question {number}: add {', '.join(missing)}")
            continue
        q = QuizQuestion(row["ask"], row["choices"], row["answer"], row["why"], row["section"])
        right.append(q.correct)
        out += [f"question {number}: {p}" for p in check_question(q, headings)]
    if len(right) > 1 and len(set(right)) == 1 and right[0] < len(LETTERS):
        out.append(f"the right answer is always {LETTERS[right[0]]}. Change the order")
    return [f"quiz.toml: {p}" for p in out]


def read_exercises(chapter: Path) -> list[Exercise]:
    """Every task of a chapter, and whether it has its hint, solution and check."""
    tasks, code = text_of(chapter / "exercises.py"), (chapter / "exercises.py").read_text("utf-8")
    solutions = text_of(chapter / "solutions.py")
    found = []
    # Each part starts with a heading such as "## ch07.e3 (core): the wrong scale".
    for part in re.split(r"^## (?=ch\d\d\.)", tasks, flags=re.M)[1:]:
        head = re.match(r"(ch\d\d\.\w+)\s*(?:\((.*?)\))?", part)
        name, level = head.group(1), head.group(2) or ""
        hint = re.search(r"<summary>Hint</summary>\s*(.*?)\s*</details>", part, re.S)
        found.append(
            Exercise(
                id=name,
                level=level,
                hint=bool(hint and hint.group(1)),
                solution=bool(re.search(rf"^## {re.escape(name)}\b", solutions, re.M)),
                check=f'"{name}": ' in code,
            )
        )
    return found


def check_exercises(chapter: Path) -> list[str]:
    """Problems of exercises.py, solutions.py and the table of tasks in the lesson."""
    found, short = read_exercises(chapter), chapter.name.split("_")[0]
    out = []
    wanted = [f"{short}.e{i}" for i in range(1, len(found) + 1)]
    if [e.id for e in found] != wanted:
        out.append(f"number the tasks {', '.join(wanted)}, not {', '.join(e.id for e in found)}")
    for level in LEVELS[:2]:
        if level not in [e.level for e in found]:
            out.append(f"add at least one {level} task")
    lesson = text_of(chapter / "main.py")
    table = dict(re.findall(r"^\| (ch\d\d\.\w+) \| ([\w-]+) \|", lesson, re.M))
    for e in found:
        if e.level not in LEVELS:
            out.append(f"{e.id}: the level must be {', '.join(LEVELS)}, not '{e.level}'")
        if not e.hint:
            out.append(f"{e.id}: add a hint inside <details><summary>Hint</summary>")
        if not e.solution:
            out.append(f"{e.id}: add the worked solution to solutions.py")
        if not e.check:
            out.append(f"{e.id}: add its check to check_all at the end of exercises.py")
        if table.get(e.id) != e.level:
            out.append(f"{e.id}: list it as {e.level} in the table 'Exercises' of main.py")
    return [f"exercises.py: {p}" for p in out]


def problems(root: Path) -> list[str]:
    """Every problem in the quizzes and exercises of all chapters."""
    out = []
    for chapter in sorted((root / "chapters").glob("ch*_*/")):
        name = chapter.relative_to(root).as_posix()
        have = {n for n in ("main.py", "quiz.toml", "exercises.py", "solutions.py")
                if (chapter / n).exists()}  # fmt: skip
        found = []  # check_chapters.py reports missing files
        if {"main.py", "quiz.toml"} <= have:
            found += check_quiz(chapter)
        if {"main.py", "exercises.py", "solutions.py"} <= have:
            found += check_exercises(chapter)
        out += [f"{name}/{p}" for p in found]
    return out


if __name__ == "__main__":
    found = problems(ROOT)
    print("\n".join(found) or "check_practice: quizzes and exercises are fine")
    sys.exit(3 if found else 0)
