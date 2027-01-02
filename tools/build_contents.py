"""Write the contents block of README.md from the chapter map and each chapter's status.

    python tools/build_contents.py            # write
    python tools/build_contents.py --check    # exit code 3 when it is out of date

Only finished chapters get a link. All others are marked "planned".
"""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"<!-- contents:start -->\n.*?<!-- contents:end -->", re.S)


def chapter_map(root: Path) -> dict:
    """curriculum/chapters.toml: release, parts and chapters."""
    return tomllib.loads((root / "curriculum/chapters.toml").read_text(encoding="utf-8"))


def finished(root: Path) -> dict[str, tuple[str, dict]]:
    """Folder and facts of every finished chapter, by id."""
    out = {}
    for path in root.glob("chapters/*/chapter.toml"):
        facts = tomllib.loads(path.read_text(encoding="utf-8"))
        if facts["status"] == "finished":
            out[facts["id"]] = (path.parent.relative_to(root).as_posix(), facts)
    return out


def study(root: Path) -> dict[str, str]:
    """Study hours of every written chapter on the laptop route, by id."""
    facts = [tomllib.loads(p.read_text("utf-8")) for p in root.glob("chapters/*/chapter.toml")]
    return {f["id"]: f"{f['study_hours']['small']:g} h" for f in facts if "study_hours" in f}


def contents(root: Path) -> str:
    """The block as text."""
    plan, ready, hours = chapter_map(root), finished(root), study(root)
    lines = []
    if plan["release"]["preview"]:
        lines += [f"> **Preview.** Release {plan['release']['name']} is open for testing. "
                  "Please tell us where you get stuck.", ""]  # fmt: skip
    if not ready:
        lines += ["No chapter is finished yet. Drafts are in the [chapters](chapters) folder. "
                  "They run, but no outside reader has tested them.", ""]  # fmt: skip
    lines += ["| Part | Chapter | After it, you can | Study | Status |", "|---|---|---|---|---|"]
    titles = {p["id"]: p["title"] for p in plan["part"]}
    seen = set()
    for c in plan["chapter"]:
        part = "" if c["part"] in seen else f"**{c['part']}. {titles[c['part']]}**"
        seen.add(c["part"])
        name = f"{c['id'][2:]} {c['title']}"
        name += f" 🏁 {c['milestone']}" if "milestone" in c else ""
        status = "planned"
        if c["id"] in ready:
            folder, facts = ready[c["id"]]
            name, status = f"[{name}]({folder}/README.md)", f"verified {facts['last_verified']}"
        able = c["able"][0].lower() + c["able"][1:]
        lines.append(f"| {part} | {name} | {able} | {hours.get(c['id'], '')} | {status} |")
    return "<!-- contents:start -->\n" + "\n".join(lines) + "\n<!-- contents:end -->"


def updated(root: Path) -> str:
    """README.md with a fresh block."""
    text = (root / "README.md").read_text(encoding="utf-8")
    return BLOCK.sub(lambda _: contents(root), text)


def problems(root: Path) -> list[str]:
    """One message when the block is out of date."""
    if not (root / "curriculum/chapters.toml").exists() or not (root / "README.md").exists():
        return []
    if updated(root) == (root / "README.md").read_text(encoding="utf-8"):
        return []
    return ["the contents in README.md are out of date. Run: python tools/build_contents.py"]


if __name__ == "__main__":
    if "--check" not in sys.argv:
        (ROOT / "README.md").write_text(updated(ROOT), encoding="utf-8", newline="\n")
    found = problems(ROOT)
    print("\n".join(found) or "the contents are up to date")
    sys.exit(3 if found else 0)
