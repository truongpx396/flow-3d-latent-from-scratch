"""Check the debugging labs. The rules are in labs/common.py, next to the code that runs a lab."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import readability  # noqa: E402

from labs import common  # noqa: E402


def problems(root: Path) -> list[str]:
    """Every problem in labs/, with the reading rules for the pages."""
    out = common.problems(root)
    for page in sorted((root / "labs").glob("lab*_*/README.md")):
        out += [str(p) for p in readability.check_file(page, root)]
    return out


if __name__ == "__main__":
    found = problems(ROOT)
    print("\n".join(found) or "check_labs: every lab is fine")
    sys.exit(3 if found else 0)
