"""Check docs/targets.toml, and write its page docs/targets.md (data model, section 3).

python tools/check_targets.py --write
"""

import datetime
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("id", "owner", "source", "what", "low", "high", "unit", "label")
MEASURED = ("run", "hardware", "date")
INTRO = (
    "<!-- GENERATED from docs/targets.toml by tools/check_targets.py --write -->\n"
    "# Targets\n\n"
    "Every number that this project promises is listed here. *Measured* means that a real run "
    "gave this result. *Estimate* means that nobody has confirmed it yet, so do not rely on it."
    "\n\nA range allows for luck and for different computers. Your result should lie inside it."
    "\n\n"
)
SYSTEMS = ("laptop", "linux", "macos", "windows")
LIMIT = 10
TIMES = (
    "## Time of the small runs\n\n"
    "Minutes for each small run. The promise is less than 10 minutes on a typical laptop (SC-013). "
    "*Laptop* is an Apple laptop with 12 cores, without its graphics chip. The other columns are "
    "the free machines of GitHub. They have few cores, so they often need two to six "
    "times as long. We have not timed a Linux or a Windows laptop yet.\n\n"
)


def read(root: Path) -> list[dict]:
    """All targets."""
    path = root / "docs" / "targets.toml"
    return (
        tomllib.loads(path.read_text(encoding="utf-8")).get("target", []) if path.exists() else []
    )


def check(target: dict) -> list[str]:
    """Problems of one target."""
    name = target.get("id", "a target without id")
    out = [f"{name}: add {f}" for f in FIELDS if f not in target]
    if out:
        return out
    if not re.fullmatch(r"(ch\d\d|app[A-Z])\.[a-z0-9_]+", name):
        out.append(f"{name}: write the id like ch07.good_samples")
    if not name.startswith(target["owner"] + "."):
        out.append(f"{name}: the id must start with its owner, {target['owner']}")
    if not re.fullmatch(r"(SC-\d{3}|FR-\d{3}|US\d\.\d|lesson)", target["source"]):
        out.append(f"{name}: source must be like SC-007, FR-024, US1.4 or lesson")
    if not target["low"] <= target["high"]:
        out.append(f"{name}: low must not be above high")
    if target["label"] not in ("estimate", "measured"):
        out.append(f"{name}: label must be estimate or measured")
    if target["label"] == "measured":
        out += [f"{name}: a measured target needs {f}" for f in MEASURED if f not in target]
        if not isinstance(target.get("date", datetime.date.today()), datetime.date):
            out.append(f"{name}: date must be a date such as 2026-12-25, without quotes")
    return out


def page(targets: list[dict], runs: list[dict] = ()) -> str:
    """The targets as one table per chapter."""
    parts = [INTRO, small_run_table(runs) if runs else ""]
    for owner in sorted({t["owner"] for t in targets}):
        parts.append(
            f"## Chapter {owner[2:]}\n\n| What | Range | Label | Measured on |\n|---|---|---|---|\n"
        )
        for t in (t for t in targets if t["owner"] == owner):
            unit = "" if t["unit"] in ("", "share") else f" {t['unit']}"
            low, high = (
                f"{t[k]:.0%}" if t["unit"] == "share" else f"{t[k]:g}" for k in ("low", "high")
            )
            where = f"{t['hardware']}, {t['date']}" if t["label"] == "measured" else "not yet"
            parts.append(f"| {t['what']} | {low} to {high}{unit} | {t['label']} | {where} |\n")
        parts.append("\n")
    return "".join(parts).rstrip() + "\n"  # fmt: skip


def small_runs(root: Path) -> list[dict]:
    """Minutes of every small run, on the laptop and on the three systems of GitHub."""
    path = root / "docs" / "targets.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")).get("small_run", [])


def check_small_runs(root: Path) -> list[str]:
    """Every chapter has its times, below the limit, and the hardware page shows the same."""
    runs = {r["name"]: r for r in small_runs(root)}
    found = {p.parents[1].name[:4] for p in (root / "chapters").glob("*/tests/test_smoke.py")}
    out = [f"small_run: add the minutes of {name}" for name in sorted(found - runs.keys())]
    path = root / "docs" / "hardware-and-cost.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    shown = dict(re.findall(r"^\| \[(\d\d) [^|]+\| ([\d.]+) \|$", text, re.M))
    for name, run in runs.items():
        if "laptop" not in run:
            out.append(f"small_run {name}: add the minutes on a laptop")
            continue
        if name.startswith("ch") and run["laptop"] >= LIMIT:
            out.append(f"small_run {name}: must stay below {LIMIT} minutes on a laptop")
        minutes = shown.get(name[2:])
        if minutes and float(minutes) != run["laptop"]:
            out.append(f"{path.name} says {minutes} minutes for {name}, not {run['laptop']}")
    return out


def small_run_table(runs: list[dict]) -> str:
    """The times of the small runs as a section of the page."""
    head = "| Run | Laptop | Linux | macOS | Windows |\n|---|---|---|---|---|\n"
    rows = []
    for run in runs:
        name = f"Chapter {run['name'][2:]}" if run["name"] != "capstone" else "Final project, small"
        times = [f"{run[s]:g}" if s in run else "not yet" for s in SYSTEMS]
        rows.append(f"| {name} | {' | '.join(times)} |\n")
    return TIMES + head + "".join(rows) + "\n"


def problems(root: Path) -> list[str]:
    """Wrong targets, double names, and an outdated page."""
    targets = read(root)
    out = [p for t in targets for p in check(t)]
    out += check_small_runs(root) if targets else []
    names = [t.get("id") for t in targets]
    out += [f"{n}: this id is used twice" for n in sorted({n for n in names if names.count(n) > 1})]
    if out or not targets:
        return out
    path = root / "docs" / "targets.md"
    if not path.exists() or path.read_text(encoding="utf-8") != page(targets, small_runs(root)):
        out.append("docs/targets.md is out of date. Run: python tools/check_targets.py --write")
    return out


if __name__ == "__main__":
    if "--write" in sys.argv:
        (ROOT / "docs/targets.md").write_text(
            page(read(ROOT), small_runs(ROOT)), encoding="utf-8", newline="\n"
        )
    found = problems(ROOT)
    print("\n".join(found) or "targets are fine")
    sys.exit(3 if found else 0)
