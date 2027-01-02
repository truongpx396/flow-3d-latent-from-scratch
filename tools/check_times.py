"""Show how much time the course needs, on the front page and on the roadmap.

    python tools/check_times.py            # exit code 3 when a page is out of date
    python tools/check_times.py --write    # write both pages

Study hours and full-size runs come from each chapter.toml. Measured minutes of the small runs come
from docs/targets.toml. So every number has one home.
"""

import math
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main"
PAGES = {"README.md": "summary", "docs/roadmap.md": "table"}
ROUTES = {"laptop": "small", "single_gpu": "full"}  # track, and its key in study_hours
HOURS_A_WEEK = 5
HEAD = (
    "| Chapter | Study, laptop route | Study, graphics card route | Small run, laptop "
    "| Small run, Colab with a T4 | Full-size run, 24 GB card |\n|---|---|---|---|---|---|"
)


def load(path: Path) -> dict:
    """A TOML file, or nothing when it does not exist."""
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def small_run(root: Path, chapter_id: str) -> dict:
    """The measured minutes of one small run."""
    runs = load(root / "docs/targets.toml").get("small_run", [])
    return next((r for r in runs if r["name"] == chapter_id), {})


def chapters(root: Path) -> list[dict]:
    """The facts of every chapter that has study hours, with its folder and measured times."""
    out = []
    for path in sorted(root.glob("chapters/ch*/chapter.toml")):
        facts = load(path)
        if "study_hours" in facts:
            run = small_run(root, facts["id"])
            out.append({**facts, "folder": path.parent.name, "run": run})
    return out


def total(rows: list[dict], key: str) -> float:
    """Study hours of some chapters on one route."""
    return sum(r["study_hours"][key] for r in rows)


def full_hours(rows: list[dict]) -> float:
    """Planned hours of the full-size runs of some chapters."""
    return sum(r.get("full", {}).get("hours", 0) for r in rows)


def laptop_minutes(rows: list[dict]) -> str:
    """Measured minutes, rounded up as on the lesson's own page."""
    count = sum(r["run"].get("laptop", 0) for r in rows)
    return "under 1 min" if count < 1 else f"{math.ceil(count)} min"


def table(root: Path) -> str:
    """One row for each chapter, under one row for its part."""
    rows, lines = chapters(root), [HEAD]
    for part in load(root / "curriculum/chapters.toml")["part"]:
        own = [r for r in rows if r["part"] == part["id"]]
        if not own:
            continue
        cells = [f"{part['id']}. {part['title']}", f"{total(own, 'small'):g} h"]
        cells += [f"{total(own, 'full'):g} h", laptop_minutes(own)]
        lines.append("| " + " | ".join(f"**{c}**" for c in cells) + " | | |")
        for r in own:
            t4, full = r["run"].get("t4"), full_hours([r])
            cells = [f"[{r['id'][2:]} {r['title']}]({GITHUB}/chapters/{r['folder']}/README.md)"]
            cells += [f"{r['study_hours'][k]:g} h" for k in ("small", "full")]
            cells += [laptop_minutes([r]), f"{t4} min" if t4 else "not measured yet"]
            lines.append("| " + " | ".join([*cells, f"{full:g} h" if full else "–"]) + " |")
    cells = ["Everything", f"{total(rows, 'small'):g} h", f"{total(rows, 'full'):g} h"]
    cells.append(laptop_minutes(rows))
    lines.append(
        "| " + " | ".join(f"**{c}**" for c in cells) + f" | | **{full_hours(rows):g} h** |"
    )
    return "\n".join(lines)


def summary(root: Path) -> str:
    """The two routes in two rows."""
    rows = chapters(root)
    lines = ["| Your route | Study | Calendar time | Computer time |", "|---|---|---|---|"]
    names = ("Laptop: every chapter in its small size", "Graphics card: also the full-size runs")
    waits = (
        f"{laptop_minutes(rows)} for all small runs together",
        f"{full_hours(rows):g} more hours on a card with 24 GB",
    )
    for name, key, wait in zip(names, ROUTES.values(), waits, strict=True):
        hours = total(rows, key)
        lines.append(
            f"| {name} | about {hours:g} hours | {hours / HOURS_A_WEEK:.0f} weeks | {wait} |"
        )
    return "\n".join(lines)


def updated(root: Path, name: str) -> str:
    """One page with a fresh block."""
    make = {"summary": summary, "table": table}[PAGES[name]]
    block = f"<!-- time:start -->\n{make(root)}\n<!-- time:end -->"
    text = (root / name).read_text(encoding="utf-8")
    return re.sub(r"<!-- time:start -->\n.*?<!-- time:end -->", lambda _: block, text, flags=re.S)


def check_numbers(root: Path) -> list[str]:
    """The same time is the same everywhere."""
    rows, out = chapters(root), []
    for track in load(root / "curriculum/tracks.toml").get("track", []):
        if track["id"] in ROUTES and total(rows, ROUTES[track["id"]]) != track["study_hours"]:
            hours = total(rows, ROUTES[track["id"]])
            out.append(f"tracks.toml says {track['study_hours']} study hours for {track['id']}, "
                       f"but its chapters add up to {hours:g}")  # fmt: skip
    for r in rows:
        if "laptop" in r["run"]:
            right = max(1, math.ceil(r["run"]["laptop"]))
            if r["smoke"]["minutes"] != right:
                out.append(f"{r['folder']}/chapter.toml: smoke minutes must be {right}, "
                           "the measured time in docs/targets.toml rounded up")  # fmt: skip
        if not re.fullmatch(r"(up to |about )?\d+( to \d+)?", r["run"].get("t4", "1")):
            out.append(f"small_run {r['id']}: write t4 like '22', 'up to 5' or '6 to 20'")
    roadmap = root / "docs/roadmap.md"
    text = roadmap.read_text(encoding="utf-8") if roadmap.exists() else ""
    for part, hours in re.findall(
        r"^\| \*\*(\w+)\. [^|]+\| \d\d–\d\d \|[^|]+\| (\d+) \|", text, re.M
    ):
        right = total([r for r in rows if r["part"] == part], "full")
        if float(hours) != right:
            out.append(f"roadmap.md says {hours} study hours for part {part}, not {right:g}")
    return out


def problems(root: Path) -> list[str]:
    """Numbers that do not fit together, and pages that are out of date."""
    if not chapters(root):
        return []
    out = check_numbers(root)
    for name in PAGES:
        if (root / name).exists() and updated(root, name) != (root / name).read_text("utf-8"):
            out.append(f"{name} is out of date. Run: python tools/check_times.py --write")
    return out


if __name__ == "__main__":
    if "--write" in sys.argv:
        for page in PAGES:
            (ROOT / page).write_text(updated(ROOT, page), encoding="utf-8", newline="\n")
    found = problems(ROOT)
    print("\n".join(found) or "the times are up to date")
    sys.exit(3 if found else 0)
