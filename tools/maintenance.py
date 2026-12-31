"""Write the monthly report: what is out of date, and what to do about it.

It lists finished chapters that nobody has checked for 6 months, pages about fast-moving topics
that nobody has read again, links that are gone, and licenses that have changed at their source.

Usage:
    python tools/maintenance.py                     # the full report; takes a few minutes
    python tools/maintenance.py --offline           # only dates and local links
    python tools/maintenance.py --accept-licenses   # record today's licenses, after reading them

GitHub answers only 60 license questions per hour without a key. Set GITHUB_TOKEN to ask more.
Exit code 3 when something needs work.
"""

import argparse
import datetime
import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chapter_facts  # noqa: E402
import check_links  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORD = "tools/known_licenses.toml"
COMPONENTS = "flow3d/components.toml"
# Pages about topics that change every few months. Each has a line "Last checked: <date>".
WATCHED = ("docs/frontier.md", "docs/resources.md")
# Pages of Hugging Face that are not a model.
NOT_MODELS = {"blog", "learn", "docs", "papers", "spaces", "tasks"}
HEADER = """# The license of every linked repository, model and dataset, as its host
# reported it when somebody last read it. "custom" is followed by a mark
# that changes with the text of the license.
# Written by: python tools/maintenance.py --accept-licenses

"""


def late_chapters(root: Path, today: datetime.date) -> list[str]:
    """Finished chapters that were not checked for 6 months."""
    out = []
    for path in sorted((root / "chapters").glob("*/chapter.toml")):
        facts = tomllib.loads(path.read_text(encoding="utf-8"))
        if chapter_facts.overdue(facts, today):
            out.append(
                f"`{path.parent.name}` was last checked on {facts['last_verified']}. Run it again "
                "from a clean setup, then set `last_verified` in its `chapter.toml`."
            )
    return out


def late_pages(root: Path, today: datetime.date) -> list[str]:
    """Pages about fast-moving topics that nobody has read for 6 months."""
    out = []
    for name in WATCHED:
        text = (root / name).read_text(encoding="utf-8") if (root / name).exists() else ""
        date = checked_on(text)
        if date is None:
            out.append(f"`{name}` needs a line such as `Last checked: 27 December 2026.`")
        elif (today - date).days > chapter_facts.OVERDUE_DAYS:
            out.append(f"`{name}` was last checked on {date}. Read it again, then change the date.")
    return out


def checked_on(text: str) -> datetime.date | None:
    """The date in a line such as 'Last checked: 27 December 2026.'"""
    found = re.search(r"^Last checked: \**(\d{4}-\d\d-\d\d|\d{1,2} [A-Z][a-z]+ \d{4})", text, re.M)
    if not found:
        return None
    form = "%Y-%m-%d" if "-" in found[1] else "%d %B %Y"
    return datetime.datetime.strptime(found[1], form).date()


def sources(urls: list[str]) -> list[str]:
    """Repositories, models and datasets among web addresses, such as 'github.com/a/b'."""
    out = set()
    for url in urls:
        parts = url.split("://")[1].split("?")[0].rstrip("/").split("/")
        if parts[0] == "github.com" and len(parts) >= 3:
            out.add("/".join(parts[:3]).removesuffix(".git"))
        elif parts[0] == "huggingface.co" and len(parts) >= 3 and parts[1] not in NOT_MODELS:
            size = 4 if parts[1] == "datasets" else 3
            if len(parts) >= size:
                out.add("/".join(parts[:size]))
    return sorted(out)


def ask_license(source: str) -> str | None:
    """The license that the host reports now, or None if it gives no clear answer."""
    host, _, name = source.partition("/")
    headers = {"User-Agent": check_links.AGENT}
    if host == "github.com":
        url = f"https://api.github.com/repos/{name}/license"
        token = os.environ.get("GITHUB_TOKEN")
        headers |= {"Authorization": f"Bearer {token}"} if token else {}
    else:
        kind = name if name.startswith("datasets/") else f"models/{name}"
        url = f"https://huggingface.co/api/{kind}"
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=20) as page:
            facts = json.load(page)
    except urllib.error.HTTPError as error:
        return "none" if host == "github.com" and error.code == 404 else None
    except (OSError, ValueError):
        return None
    if host == "github.com":
        name = (facts.get("license") or {}).get("spdx_id") or "NOASSERTION"
        return f"custom {facts['sha'][:8]}" if name == "NOASSERTION" else name
    found = [t.split(":", 1)[1] for t in facts.get("tags", []) if t.startswith("license:")]
    return found[0] if found else "none"


def ask_licenses(
    wanted: list[str], asker: Callable[[str], str | None] = ask_license
) -> dict[str, str | None]:
    """Licenses of many sources, a few at a time."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(wanted, pool.map(asker, wanted), strict=True))


def known_licenses(root: Path) -> dict[str, str]:
    """The licenses that a person has read."""
    path = root / RECORD
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def components(root: Path) -> dict[str, str]:
    """Pretrained parts, with the license that our own list states."""
    path = root / COMPONENTS
    found = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {c["url"].split("://")[1]: c["license"] for c in found.get("component", [])}


def changed_licenses(
    known: dict[str, str], stated: dict[str, str], now: dict[str, str | None]
) -> list[str]:
    """Sources whose license is not the one that we have read."""
    out = []
    accept = "then run `python tools/maintenance.py --accept-licenses`."
    for source, found in sorted(now.items()):
        where = f"[{source}](https://{source})"
        if found is None:
            continue
        if source in stated and found.lower() != stated[source].lower():
            out.append(f"{where}: `{COMPONENTS}` says {stated[source]}, its page says {found}.")
        if source not in known:
            out.append(f"{where} is new, with the license {found}. Read it, {accept}")
        elif known[source] != found:
            out.append(
                f"{where} changed from {known[source]} to {found}. Read it. Stop using the source "
                f"if it no longer allows commercial use. Correct our pages, {accept}"
            )
    return out


def write_licenses(path: Path, now: dict[str, str | None], known: dict[str, str]) -> None:
    """Record today's licenses. A source without an answer keeps its old line."""
    lines = {s: found or known.get(s) for s, found in now.items()}
    text = "".join(f'"{s}" = "{found}"\n' for s, found in sorted(lines.items()) if found)
    path.write_text(HEADER + text, encoding="utf-8", newline="\n")


def report(parts: dict[str, list[str]], notes: dict[str, list[str]], today: datetime.date) -> str:
    """The report as Markdown."""
    count = sum(map(len, parts.values()))
    out = [f"Written on {today} by `tools/maintenance.py`.", ""]
    out += [f"**{count} thing(s) need work.**" if count else "**Nothing needs work.**", ""]
    for title, lines in parts.items():
        out += [f"## {title}", "", *([f"- [ ] {x}" for x in lines] or ["Nothing."]), ""]
    for title, lines in notes.items():
        if lines:
            out += [f"## {title}", "", *(f"- {x}" for x in lines), ""]
    return "\n".join(out)


def online_parts(root: Path) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Dead links and changed licenses, and what a person must open."""
    used = check_links.web_links(root)
    gone, unclear = [], []
    for url, (state, reason) in sorted(check_links.check_online(list(used)).items()):
        line = f"<{url}> ({reason}), used in {', '.join(used[url])}"
        if state == check_links.GONE:
            gone.append(f"{line}. Find its new address, or remove the link.")
        elif state == check_links.UNCLEAR:
            unclear.append(line)
    stated = components(root)
    now = ask_licenses(sorted({*sources(list(used)), *stated}))
    silent = [f"License of <https://{s}>" for s, found in now.items() if found is None]
    parts = {
        "Links that are gone": gone,
        "Licenses that changed": changed_licenses(known_licenses(root), stated, now),
    }
    return parts, {"No clear answer: open these yourself": unclear + silent}


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="ask nothing on the internet")
    parser.add_argument("--accept-licenses", action="store_true", help="record today's licenses")
    parser.add_argument("--output", type=Path, help="write the report to this file")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root, today = args.root.resolve(), datetime.date.today()
    if args.accept_licenses:
        wanted = sorted({*sources(list(check_links.web_links(root))), *components(root)})
        now = ask_licenses(wanted)
        write_licenses(root / RECORD, now, known_licenses(root))
        silent = [s for s, found in now.items() if found is None]
        print(f"wrote {RECORD}: {len(now) - len(silent)} licenses")
        print("\n".join(f"no answer: {s}" for s in silent) or "every source answered")
        return 3 if silent else 0
    parts = {
        "Chapters not checked for 6 months": late_chapters(root, today),
        "Pages not checked for 6 months": late_pages(root, today),
        "Broken links inside the project": check_links.problems(root),
    }
    notes: dict[str, list[str]] = {}
    if not args.offline:
        more, notes = online_parts(root)
        parts |= more
    text = report(parts, notes, today)
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 3 if any(parts.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
