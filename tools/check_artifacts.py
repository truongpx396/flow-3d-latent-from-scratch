"""Check artifacts/manifest.toml, the list of downloads."""

from pathlib import Path

from flow3d.cli.fetch import check_entry, read_manifest


def problems(root: Path) -> list[str]:
    """What breaks the rules, in plain words."""
    path = root / "artifacts" / "manifest.toml"
    if not path.exists():
        return ["add artifacts/manifest.toml"]
    entries = read_manifest(path)
    out = [p for e in entries for p in check_entry(e)]
    ids = [e.get("id") for e in entries]
    out += [f"{i}: this id is used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for e in entries:
        if "data_card" in e and not (root / f"data/cards/{e['data_card']}.md").exists():
            out.append(f"{e.get('id')}: add its dataset card data/cards/{e['data_card']}.md")
    return out
