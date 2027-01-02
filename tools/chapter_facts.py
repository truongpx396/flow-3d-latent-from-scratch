"""Check every fact in chapter.toml, and who owns which library file (data model, section 1)."""

import ast
import datetime
import re
import tomllib
from pathlib import Path

import build_chapters
from check_tracks import IDS as TRACKS

PARTS = ("0", "I", "II", "III", "IV", "V", "VI", "appendix")
STAGES = ("none", "shape_source", "autoencoder", "generator", "decoder", "reporter")
TRACK_VALUES = ("required", "optional", "skip")
STATUSES = ("planned", "drafted", "finished")
FIELDS = ("id", "title", "part", "story", "goals", "needs_chapters", "needs_artifacts")
FIELDS += ("makes_artifacts", "changes_stage", "tracks", "reading_minutes", "smoke")
FIELDS += ("reused_parts", "status", "last_verified")
OVERDUE_DAYS = 183
# Words that start a topic, not something the learner can do.
NOT_VERBS = {"the", "a", "an", "how", "what", "why", "understanding", "introduction", "overview"}
NOT_VERBS |= {"about", "learning", "basics", "your", "knowledge"}
SHARED = ("flow3d.core", "flow3d.simple", "flow3d.cli")


def read(path: Path, key: str) -> list[dict]:
    """A list from a TOML file, or nothing when the file does not exist."""
    return tomllib.loads(path.read_text(encoding="utf-8")).get(key, []) if path.exists() else []


def order(chapter_id: str) -> int:
    """Reading order: appendices can be read before any chapter."""
    return int(chapter_id[2:]) if re.fullmatch(r"ch\d\d", chapter_id) else -1


def check_facts(chapter: Path, facts: dict, root: Path) -> list[str]:
    """All problems in one chapter.toml."""
    missing = [f"add {f}" for f in FIELDS if f not in facts]
    if missing:
        return missing
    out = _check_names(chapter, facts, root) + _check_runs(chapter, facts)
    known = {p["id"] for p in read(root / "flow3d/components.toml", "component")}
    stored = {a["id"] for a in read(root / "artifacts/manifest.toml", "artifact")}
    out += [f"reused_parts: {p!r} is not in flow3d/components.toml" for p in facts["reused_parts"]
            if p not in known]  # fmt: skip
    for key in ("needs_artifacts", "makes_artifacts"):
        out += [f"{key}: {a!r} is not in artifacts/manifest.toml" for a in facts[key]
                if a not in stored]  # fmt: skip
    return out + _check_status(chapter, facts, root)


def _check_names(chapter: Path, f: dict, root: Path) -> list[str]:
    out = []
    pattern = r"ch\d\d" if chapter.parent.name == "chapters" else r"app[A-Z]"
    folder = chapter.name.split("_")[0]
    folder = folder if folder.startswith("ch") else f"app{folder}"
    if not re.fullmatch(pattern, f["id"]) or f["id"] != folder:
        out.append(f"id must be {folder!r}, like the folder")
    if len(f["title"]) > 60:
        out.append(f"title has {len(f['title'])} characters, and 60 is the limit")
    if f["part"] not in PARTS:
        out.append(f"part must be one of {', '.join(PARTS)}")
    planned = {c["id"]: c for c in read(root / "curriculum/chapters.toml", "chapter")}
    if f["id"] in planned and planned[f["id"]]["part"] != f["part"]:
        out.append(f"part must be {planned[f['id']]['part']!r}, as in curriculum/chapters.toml")
    if not f["story"] or not all(isinstance(s, int) and 1 <= s <= 9 for s in f["story"]):
        out.append("story must list the user stories it serves, from 1 to 9")
    if not 3 <= len(f["goals"]) <= 6:
        out.append(f"goals must have 3 to 6 entries, not {len(f['goals'])}")
    for goal in f["goals"]:
        first = goal.split()[0] if goal.split() else ""
        if not first[:1].isupper() or first.lower() in NOT_VERBS:
            out.append(f"goals: start with a verb, such as 'Build': {goal!r}")
    for other in f["needs_chapters"]:
        later = f["id"].startswith("ch") and order(other) >= order(f["id"])
        if not re.fullmatch(r"ch\d\d|app[A-Z]", other) or later:
            out.append(f"needs_chapters: {other!r} must be an earlier chapter")
    if f["changes_stage"] not in STAGES:
        out.append(f"changes_stage must be one of {', '.join(STAGES)}")
    return out


def _check_runs(chapter: Path, f: dict) -> list[str]:
    out = []
    tracks = f["tracks"]
    if set(tracks) != set(TRACKS) or not set(tracks.values()) <= set(TRACK_VALUES):
        out.append(f"tracks must set {', '.join(TRACKS)} to {', '.join(TRACK_VALUES)}")
    if not isinstance(f["reading_minutes"], int | float) or f["reading_minutes"] <= 0:
        out.append("reading_minutes must be more than 0")
    study = f.get("study_hours", {})
    if f["id"].startswith("ch") and not 0 < study.get("small", 0) <= study.get("full", 0):
        out.append("study_hours must be like { small = 3, full = 6 }, and small not above full")
    smoke = f["smoke"]
    out += [f"smoke: add {k}" for k in ("minutes", "memory_gb", "disk_gb") if k not in smoke]
    if smoke.get("minutes", 0) >= 10:
        out.append("smoke: minutes must be below 10")
    if (chapter / "configs/full.toml").exists() and "full" not in f:
        out.append("full: this chapter has a full run, so list what it needs")
    if "full" in f:
        needed = ("hardware", "hours", "memory_gb", "disk_gb", "cost_usd")
        out += [f"full: add {k}" for k in needed if k not in f["full"]]
    return out


def _check_status(chapter: Path, f: dict, root: Path) -> list[str]:
    if f["status"] not in STATUSES:
        return [f"status must be one of {', '.join(STATUSES)}"]
    dates = [f["last_verified"], f.get("gpu_verified", f["last_verified"])]
    if not all(isinstance(d, datetime.date) for d in dates):
        return ["last_verified and gpu_verified must be dates such as 2026-12-25, without quotes"]
    if f["status"] != "finished":
        return []
    out = []
    reader = f.get("outside_reader", {})
    if not isinstance(reader, dict) or not {"name", "date"} <= set(reader):
        out.append("finished chapters need outside_reader with a name and a date")
    main = chapter / "main.py"
    cells = build_chapters.read_cells(main) if main.exists() else []
    if any("gpu" in c["tags"] for c in cells) and "gpu_verified" not in f:
        out.append("finished chapters with gpu cells need gpu_verified")
    mine = [t for t in read(root / "docs/targets.toml", "target") if t.get("owner") == f["id"]]
    out += [f"target {t['id']} is still an estimate" for t in mine if t["label"] != "measured"]
    if not mine:
        out.append("finished chapters need at least one measured target in docs/targets.toml")
    return out


def overdue(facts: dict, today: datetime.date | None = None) -> bool:
    """True for a finished chapter that nobody has checked for 6 months."""
    age = (today or datetime.date.today()) - facts["last_verified"]
    return facts["status"] == "finished" and age.days > OVERDUE_DAYS


def check_ownership(chapters: list[Path], root: Path) -> dict[Path, list[str]]:
    """A chapter may use shared code, itself and earlier chapters, and nothing later."""
    owner: dict[str, Path] = {}
    cells = {
        c: build_chapters.read_cells(c / "main.py") for c in chapters if (c / "main.py").exists()
    }
    for chapter, own in cells.items():
        for path in build_chapters.exports(own, chapter.name):
            owner[path[:-3].replace("/", ".")] = chapter
    out: dict[Path, list[str]] = {}
    for chapter, own in cells.items():
        for module in sorted(_imports(own)):
            if module == "flow3d" or module.startswith(SHARED):
                continue
            maker = owner.get(module)
            if maker is None:
                out.setdefault(chapter, []).append(f"imports {module}, which no chapter writes")
            elif order(maker.name[:4]) > order(chapter.name[:4]):
                message = f"imports {module}, which a later chapter writes ({maker.name})"
                out.setdefault(chapter, []).append(message)
    return out


def _imports(cells: list[dict]) -> set[str]:
    found = set()
    for cell in cells:
        if cell["kind"] != "code":
            continue
        for node in ast.walk(ast.parse(cell["source"])):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.add(node.module)
            elif isinstance(node, ast.Import):
                found |= {a.name for a in node.names}
    return {m for m in found if m == "flow3d" or m.startswith("flow3d.")}
