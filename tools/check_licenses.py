"""Check the licenses of every installed package, also of packages that others bring along.

Rejected are licenses that forbid commercial use, and a few packages that the project decided
against (research R5 and R10). Install all groups first, so that nothing is missed:

    uv sync --group geometry && uv run python tools/check_licenses.py
"""

import re
import sys
from importlib import metadata
from pathlib import Path

REJECTED_PACKAGES = {
    "nvdiffrast": "allows only research use",
    "nvdiffrec": "allows only research use",
    "diso": "CC BY-NC 4.0 forbids commercial use",
}
REJECTED_WORDS = (
    r"non-?\s?commercial",
    r"\bCC[- ]BY[- ]NC",
    r"research (use )?only",
    r"\bAGPL",
    r"Affero",
    r"(?<!Lesser )General Public License(?! v?\d* ?(or later )?with exceptions)",
    r"(?<![AL])GPL-?v?[23]",
)
# Read by a person. The reason says why the words above do not apply.
ACCEPTED: dict[str, str] = {}


def license_of(package: metadata.Distribution) -> str:
    """All license words of a package: the field, or the first lines of a long text."""
    facts = package.metadata
    words = [facts.get("License-Expression") or ""]
    words += [c for c in facts.get_all("Classifier") or [] if c.startswith("License")]
    text = facts.get("License") or ""
    words.append(" ".join(text.split())[:200])
    return " | ".join(w for w in words if w)


def check_package(name: str, license_text: str) -> str | None:
    """A problem in plain words, or None."""
    name = name.lower().replace("_", "-")
    if name in REJECTED_PACKAGES:
        return f"{name} {REJECTED_PACKAGES[name]}: remove it, or the package that needs it"
    if name in ACCEPTED:
        return None
    for word in REJECTED_WORDS:
        found = re.search(word, license_text, re.IGNORECASE)
        if found:
            return (
                f"{name} has the license {found.group(0)!r}: remove it, or add it to ACCEPTED "
                "in tools/check_licenses.py with a reason"
            )
    return None


def problems(root: Path) -> list[str]:
    """Problems among all installed packages."""
    found = (check_package(p.metadata["Name"], license_of(p)) for p in metadata.distributions())
    return sorted({p for p in found if p})


if __name__ == "__main__":
    rejected = problems(Path())
    print("\n".join(rejected) or f"{len(list(metadata.distributions()))} packages are fine")
    sys.exit(3 if rejected else 0)
