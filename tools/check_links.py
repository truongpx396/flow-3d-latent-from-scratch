"""Check the links of all pages.

Adapted from Omni-from-Scratch (https://github.com/truongpx396/Omni-from-scratch), Apache-2.0.
Changes: links to files and headings are checked too, one site gets only one request at a time,
and "gone" is kept apart from "no clear answer".

Usage:
    python tools/check_links.py             # files, headings and resource entries, no internet
    python tools/check_links.py --online    # also every web page; takes a few minutes

`check_chapters.py` runs the first form with every change. The monthly report runs the second.
Exit code 3 when a link is broken. Standard library only.
"""

import argparse
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = re.compile(r"https://github\.com/truongpx396/flow-3d-latent-from-scratch/(?:blob|tree)/main/")
# Made by a run or by the website build, or not filled in yet.
SKIPPED = {"runs", "site", "templates"}
SITE_COPIES = "docs/chapters/"
AGENT = "Mozilla/5.0 (compatible; course-link-check/1.0)"
RESOURCES = "docs/resources.md"
# Chapters of the resource page whose tables need a license column (data model, section 14).
LICENSED = ("## 3.", "## 5.", "## 6.")
OK, GONE, UNCLEAR = "ok", "gone", "unclear"


def pages(root: Path) -> list[Path]:
    """All Markdown pages of the project."""
    out = []
    for folder in root.iterdir():
        hidden = folder.name.startswith(".") or folder.name in SKIPPED
        out += [] if hidden or not folder.is_dir() else folder.rglob("*.md")
    names = {p: p.relative_to(root).as_posix() for p in [*root.glob("*.md"), *out]}
    return sorted(p for p, name in names.items() if not name.startswith(SITE_COPIES))


def without_code(text: str) -> str:
    """The text without code, because code can look like a link."""
    text = re.sub(r"^(```|~~~).*?^\1", "", text, flags=re.M | re.S)
    return re.sub(r"`[^`\n]*`", "", text)


def links(text: str) -> list[str]:
    """Targets of all links and pictures, without doubles, in reading order."""
    text = without_code(text)
    found = re.findall(r"\]\(<?((?:[^()\s>]|\([^()\s]*\))+)>?(?:\s+\"[^\"]*\")?\)", text)
    found += re.findall(r"^\[[^\]]+\]: +(\S+)", text, flags=re.M)
    found += re.findall(r"<(https?://[^>\s]+)>", text)
    found += re.findall(r"(?:src|href|poster)=\"([^\"]+)\"", text)
    return list(dict.fromkeys(found))


def anchors(text: str) -> set[str]:
    """Names of all headings, written the way GitHub writes them."""
    out, seen = set(re.findall(r"(?:id|name)=\"([^\"]+)\"", text)), {}
    text = re.sub(r"^(```|~~~).*?^\1", "", text, flags=re.M | re.S)
    for heading in re.findall(r"^#{1,6} +(.+?)\s*#*$", text, re.M):
        words = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        name = re.sub(r"[^\w\- ]", "", words.lower()).replace(" ", "-")
        seen[name] = seen.get(name, -1) + 1
        out.add(f"{name}-{seen[name]}" if seen[name] else name)
    return out


def local_target(page: Path, link: str, root: Path) -> Path | None:
    """The file that a link means, or None for a page of somebody else."""
    path = urllib.parse.unquote(link.split("#")[0].split("?")[0])
    if OWN.match(link):
        return root / OWN.sub("", path)
    if re.match(r"[a-z][a-z0-9+.-]*:", link):
        return None
    if not path:
        return page
    target = root / path.lstrip("/") if path.startswith("/") else page.parent / path
    # The website build copies the lessons and their saved shapes into docs/chapters.
    name = _name(target, root)
    lesson = re.fullmatch(r"docs/((?:chapters|appendix)/\w+)\.md", name)
    shape = re.fullmatch(r"docs/(chapters/\w+)/(\w+\.(?:glb|png))", name)
    if shape:
        return root / shape[1] / "expected/images" / shape[2]
    return root / lesson[1] / "README.md" if lesson else target


def _name(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _source(page: Path) -> str:
    made = page.name == "README.md" and (page.parent / "main.py").exists()
    return " (change main.py, then build the views again)" if made else ""


def check_page(page: Path, root: Path) -> list[str]:
    """Links of one page to missing files or missing headings."""
    out = []
    for link in links(page.read_text(encoding="utf-8")):
        target = local_target(page, link, root)
        if target is None:
            continue
        where = f"{_name(page, root)}: the link {link}"
        anchor = urllib.parse.unquote(link.partition("#")[2])
        # The website holds only docs/, so its pages need full addresses for all other files.
        plain = not re.match(r"https?:|#", link) and _name(page, root).startswith("docs/")
        if plain and not _name(page.parent / link.split("#")[0], root).startswith("docs/"):
            out.append(f"{where} does not work on the website: write the full GitHub address")
        elif not target.exists():
            out.append(f"{where} leads to no file: correct or remove it{_source(page)}")
        elif anchor and target.suffix == ".md":
            if anchor not in anchors(target.read_text(encoding="utf-8")):
                name = _name(target, root)
                out.append(f"{where} leads to no heading of {name}: correct it{_source(page)}")
    return out


def check_resources(text: str) -> list[str]:
    """Tables of models, data and tools state a license in every row."""
    out = []
    for part in re.split(r"^(?=## )", text, flags=re.M):
        if not part.startswith(LICENSED):
            continue
        column = None
        for line in part.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not line.startswith("|"):
                column = None
            elif column is None:
                column = next((i for i, c in enumerate(cells) if "License" in c), -1)
                if column < 0:
                    out.append(f"{RESOURCES}: add a License column to the table '{line}'")
            elif 0 <= column and (len(cells) <= column or not cells[column]):
                out.append(f"{RESOURCES}: state the license in the row '{cells[0]}'")
    return out


def problems(root: Path) -> list[str]:
    """Everything that can be checked without the internet."""
    out = [p for page in pages(root) for p in check_page(page, root)]
    resources = root / RESOURCES
    if resources.exists():
        out += check_resources(resources.read_text(encoding="utf-8"))
    return out


def web_links(root: Path) -> dict[str, list[str]]:
    """Every web address, with the pages that use it."""
    out: dict[str, list[str]] = {}
    for page in pages(root):
        for link in links(page.read_text(encoding="utf-8")):
            if link.startswith(("http://", "https://")) and local_target(page, link, root) is None:
                if urllib.parse.urlparse(link).hostname not in ("localhost", "127.0.0.1"):
                    out.setdefault(link.split("#")[0], []).append(_name(page, root))
    return out


def ask(url: str, timeout: float = 20.0) -> tuple[str, str]:
    """Is a web page still there? Returns ok, gone or unclear, and the reason."""
    answer = (UNCLEAR, "no answer")
    for method in ("HEAD", "GET", "GET"):
        request = urllib.request.Request(url, method=method, headers={"User-Agent": AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as page:
                return OK, str(page.status)
        except urllib.error.HTTPError as error:
            # Some sites refuse programs (403), or are busy (429, 5xx). Then a person must look.
            answer = (GONE if error.code in (404, 410) else UNCLEAR, str(error.code))
        except (OSError, ValueError) as error:
            reason = str(getattr(error, "reason", error))
            # A name that no longer exists is gone. A slow site is not.
            lost = "nodename nor servname" in reason or "Name or service not known" in reason
            answer = (GONE if lost else UNCLEAR, reason)
        time.sleep(1)
    return answer


def check_online(
    urls: list[str], asker: Callable[[str], tuple[str, str]] = ask, pause: float = 0.3
) -> dict[str, tuple[str, str]]:
    """Ask for every page. Several sites at once, but one page at a time from each site."""
    sites: dict[str, list[str]] = {}
    for url in urls:
        sites.setdefault(urllib.parse.urlparse(url).netloc, []).append(url)

    def visit(group: list[str]) -> list[tuple[str, tuple[str, str]]]:
        out = []
        for url in group:
            out.append((url, asker(url)))
            time.sleep(pause)
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(item for group in pool.map(visit, sites.values()) for item in group)


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--online", action="store_true", help="also ask for every web page")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    broken = problems(root)
    if args.online:
        used = web_links(root)
        for url, (state, reason) in sorted(check_online(list(used)).items()):
            line = f"{url} ({reason}), used in {', '.join(used[url])}"
            if state == GONE:
                broken.append(f"gone: {line}")
            elif state == UNCLEAR:
                print(f"open it yourself: {line}")
        print(f"{len(used)} web pages asked")
    print("\n".join(broken) or "check_links: all links are fine")
    return 3 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
