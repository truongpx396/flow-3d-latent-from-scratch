"""Diagrams are valid pictures that work without color."""

import xml.etree.ElementTree as ET
from pathlib import Path

import diagrams

ROOT = Path(__file__).resolve().parents[2]


def test_every_kind_has_its_own_word_and_border():
    looks = [(pattern, kind == "network") for kind, (_, _, pattern, _) in diagrams.KINDS.items()]
    words = [word for *_, word in diagrams.KINDS.values()]
    assert len(set(words)) == len(words)
    assert len(set(looks)) >= 5  # shape and file share a border, and their words differ


def test_picture_is_valid_and_described():
    d = diagrams.Diagram(400, 200, "A < B & C")
    d.box("a", 10, 10, "Noise\n64 x 64", "noise")
    d.box("b", 250, 10, "Model", "network")
    d.arrow("a", "b", "tokens")
    root = ET.fromstring(d.svg())
    assert root.get("aria-label") == "A < B & C"
    assert "tokens" in "".join(root.itertext())


def test_saved_color_key_is_up_to_date():
    saved = (ROOT / "docs/images/diagram-key.svg").read_text(encoding="utf-8")
    assert saved == diagrams.color_key().svg()
