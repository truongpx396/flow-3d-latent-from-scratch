"""Check dataset cards, credit lists and the size of the bundled samples.

    python tools/check_data.py

The rules are in specs/001-3d-latent-curriculum/data-model.md, section 7.
"""

import sys
from pathlib import Path

from flow3d.data.credits import card_problems, license_problem, read_card, read_credits
from flow3d.data.pack import ENDINGS

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_LIMIT = 20_000_000  # bytes for all bundled samples together


def check_card(path: Path, root: Path) -> list[str]:
    """Problems of one dataset card."""
    try:
        card = read_card(path)
    except ValueError as problem:  # also covers broken TOML
        return [str(problem)]
    out = card_problems(card)
    if card.get("id") != path.stem:
        out.append(f"id must be {path.stem!r}, like the file name")
    if card.get("sample") and not (root / card["sample"]).exists():
        out.append(f"the sample {card['sample']} does not exist")
    return out


def check_samples(folder: Path) -> list[str]:
    """Every sample has a usable license, and every credit has a file."""
    files = {f.stem for f in folder.iterdir() if f.suffix.lower() in ENDINGS}
    credits = read_credits(folder)
    if credits is None:
        return ["add CREDITS.csv"]
    out = [
        f"{name}: {why}" for name in sorted(files) if (why := license_problem(credits.get(name)))
    ]
    out += [f"{name}: is in CREDITS.csv, but has no file" for name in sorted(set(credits) - files)]
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    if size > SAMPLE_LIMIT:
        out.append(f"samples need {size / 1e6:.1f} MB, more than 20 MB")
    return out


def problems(root: Path = ROOT) -> list[str]:
    """All problems below data/."""
    out = []
    cards = sorted((root / "data/cards").glob("*.md"))
    if not cards:
        out.append("data/cards: add at least one dataset card")
    for card in cards:
        out += [f"data/cards/{card.name}: {p}" for p in check_card(card, root)]
    if (root / "data/samples").is_dir():
        out += [f"data/samples: {p}" for p in check_samples(root / "data/samples")]
    return out


def main() -> int:
    """Print all problems. Returns 1 when there are any."""
    found = problems()
    print("\n".join(found) or "check_data: all cards and credits are fine")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
