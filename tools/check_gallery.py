"""Check the failure gallery. The rules are in tools/build_gallery.py, next to the page maker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_gallery import problems  # noqa: E402

if __name__ == "__main__":
    found = problems(Path(__file__).resolve().parents[1])
    print("\n".join(found) or "check_gallery: every entry is fine")
    sys.exit(3 if found else 0)
