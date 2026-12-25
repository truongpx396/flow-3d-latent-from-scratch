"""Draw the diagrams of the lessons as SVG files, all in one style.

The colors and their meaning are in docs/diagram-style.md. Every box also carries a small word
for its kind and its own border, so the pictures work without color.

    from diagrams import Diagram
    d = Diagram(640, 160, "Noise becomes a shape")
    d.box("noise", 20, 50, "Noise", "noise")
    d.box("model", 250, 50, "Model", "network")
    d.arrow("noise", "model", "64 tokens")
    d.save("chapters/ch05_flow_transformer/images/overview.svg")
"""

from html import escape
from pathlib import Path

# kind: (fill, border, border pattern, word shown in the corner)
KINDS = {
    "shape": ("#dbeafe", "#1d4ed8", "", "shape"),
    "latent": ("#ffedd5", "#c2410c", "6 3", "latent"),
    "network": ("#dcfce7", "#15803d", "", "learns"),
    "noise": ("#e5e7eb", "#4b5563", "2 3", "noise"),
    "loss": ("#fee2e2", "#b91c1c", "10 3", "compare"),
    "file": ("#f3e8ff", "#7e22ce", "", "file"),
    "step": ("#f8fafc", "#475569", "", "step"),
}
INK, PAPER = "#1f2937", "#ffffff"
FONT = "font-family='system-ui, Helvetica, Arial, sans-serif'"


class Diagram:
    """Boxes and arrows on a white background, readable on light and dark pages."""

    def __init__(self, width: int, height: int, description: str):
        self.width, self.height, self.description = width, height, description
        self.boxes: dict[str, tuple[float, float, float, float]] = {}
        self.parts: list[str] = []

    def box(
        self, name: str, x: float, y: float, text: str, kind: str, width: float = 130, height=64
    ) -> None:
        """A labelled box. Lines in `text` are split at line breaks."""
        fill, border, pattern, word = KINDS[kind]
        self.boxes[name] = (x, y, width, height)
        thick = 3 if kind == "network" else 1.8
        self.parts.append(
            f"<rect x='{x}' y='{y}' width='{width}' height='{height}' rx='8' fill='{fill}' "
            f"stroke='{border}' stroke-width='{thick}' stroke-dasharray='{pattern}'/>"
        )
        self.text(x + width / 2, y + 13, word, size=10, color=border)
        lines = text.split("\n")
        top = y + height / 2 + 9 - 8 * (len(lines) - 1)
        for i, line in enumerate(lines):
            self.text(x + width / 2, top + 16 * i, line, size=14, bold=i == 0)

    def text(self, x, y, words: str, size=13, color=INK, bold=False, anchor="middle") -> None:
        """Words at a place. (x, y) is the middle of the baseline."""
        weight = " font-weight='600'" if bold else ""
        self.parts.append(
            f"<text x='{x}' y='{y}' font-size='{size}' fill='{color}' text-anchor='{anchor}' "
            f"{FONT}{weight}>{escape(words)}</text>"
        )

    def arrow(self, start: str, end: str, words: str = "") -> None:
        """An arrow between two boxes, sideways or downward, with a label."""
        ax, ay, aw, ah = self.boxes[start]
        bx, by, bw, bh = self.boxes[end]
        if ax + aw <= bx:  # to the right
            p, q = (ax + aw, ay + ah / 2), (bx - 3, by + bh / 2)
        elif bx + bw <= ax:  # to the left
            p, q = (ax, ay + ah / 2), (bx + bw + 3, by + bh / 2)
        elif ay < by:  # down
            p, q = (ax + aw / 2, ay + ah), (bx + bw / 2, by - 3)
        else:  # up
            p, q = (ax + aw / 2, ay), (bx + bw / 2, by + bh + 3)
        self.line(p, q)
        if words:
            sideways = abs(p[0] - q[0]) >= abs(p[1] - q[1])
            x, y = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            self.text(x if sideways else x + 6, y - 7 if sideways else y + 4, words, 12,
                      anchor="middle" if sideways else "start")  # fmt: skip

    def line(self, p, q, color: str = INK, pattern: str = "", head: bool = True) -> None:
        """A straight line from p to q."""
        tip = " marker-end='url(#tip)'" if head else ""
        self.parts.append(
            f"<line x1='{p[0]:.1f}' y1='{p[1]:.1f}' x2='{q[0]:.1f}' y2='{q[1]:.1f}' "
            f"stroke='{color}' stroke-width='1.8' stroke-dasharray='{pattern}'{tip}/>"
        )

    def add(self, svg: str) -> None:
        """Any other SVG element."""
        self.parts.append(svg)

    def svg(self) -> str:
        """The whole picture as text."""
        body = "\n".join(self.parts)
        return (
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {self.width} {self.height}' "
            f"width='{self.width}' height='{self.height}' role='img' "
            f"aria-label='{escape(self.description, quote=True)}'>\n"
            f"<title>{escape(self.description)}</title>\n"
            "<defs><marker id='tip' viewBox='0 0 8 8' refX='7' refY='4' markerWidth='7' "
            f"markerHeight='7' orient='auto'><path d='M0 0L8 4L0 8z' fill='{INK}'/></marker>"
            "</defs>\n"
            f"<rect width='{self.width}' height='{self.height}' rx='10' fill='{PAPER}'/>\n"
            f"{body}\n</svg>\n"
        )

    def save(self, path: Path | str) -> Path:
        """Write the file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg(), encoding="utf-8", newline="\n")
        return path


def color_key() -> Diagram:
    """The picture in docs/diagram-style.md: one box of every kind."""
    d = Diagram(1047, 110, "One box of every kind: shape, latent, network, noise, loss, file, step")
    words = ("A 3D shape", "A small code", "A network", "Random numbers", "A loss", "A saved file")
    words += ("A step",)
    for i, (kind, text) in enumerate(zip(KINDS, words, strict=True)):
        d.box(kind, 15 + 147 * i, 23, text, kind, width=135)
    return d


if __name__ == "__main__":
    print(color_key().save(Path(__file__).resolve().parents[1] / "docs/images/diagram-key.svg"))
