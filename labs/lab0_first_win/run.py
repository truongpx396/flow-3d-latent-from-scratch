"""Lab 0. Run: python labs/lab0_first_win/run.py"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow3d.core.conventions import box_distance, cell_centers
from flow3d.core.metrics import overlap
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.plots import line_plot
from labs import common

CHAIR = torch.tensor([  # the chair of chapter 01: low corner, high corner
    [[-0.25, -0.05, -0.25], [0.25, 0.03, 0.25]], [[-0.25, 0.03, -0.25], [0.25, 0.50, -0.17]],
    [[-0.25, -0.50, -0.25], [-0.17, -0.05, -0.17]], [[0.17, -0.50, -0.25], [0.25, -0.05, -0.17]],
    [[-0.25, -0.50, 0.17], [-0.17, -0.05, 0.25]], [[0.17, -0.50, 0.17], [0.25, -0.05, 0.25]],
])


def chair_distance(points: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (..., 3) to the chair."""
    return torch.stack([box_distance(points, low, high) for low, high in CHAIR]).amin(dim=0)


class ShapeNet(torch.nn.Module):
    """The network of chapter 01: a point goes in, its signed distance comes out."""

    def __init__(self, width: int = 96, waves: int = 4):
        super().__init__()
        self.register_buffer("speeds", torch.pi * 2.0 ** torch.arange(waves))
        sizes, layers = [3 + 6 * waves, width, width, width], []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
        self.layers = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (batch, 3). Returns distances: (batch,)."""
        angles = (points[:, :, None] * self.speeds).flatten(1)
        return self.layers(torch.cat([points, angles.sin(), angles.cos()], dim=1))[:, 0]


def experiment(code, keep: Path) -> dict:
    """Train with the learner's loop, then draw the loss and the chair that the network knows."""
    torch.manual_seed(0)
    points = torch.rand(100_000, 3) - 0.5
    near = points[chair_distance(points).abs() < 0.05]  # most details are near the surface
    points = torch.cat([points[: len(near)], near])
    model = ShapeNet()
    losses = code.train(model, points, chair_distance(points))
    centers = cell_centers(48)
    with torch.no_grad():
        learned = torch.cat([model(p) for p in centers.reshape(-1, 3).split(50_000)])
    learned, true = learned.view(1, 48, 48, 48), chair_distance(centers)[None]
    match = overlap(learned, true).item()
    return {
        "numbers": {"loss of the first step": f"{losses[0]:.3f}",
                    "loss at the end": f"{np.mean(losses[-50:]):.3f}",
                    "overlap with the true chair": f"{match:.2f}"},
        "losses": losses,
        "overlap": match,
        "picture": draw(losses, true, learned),
    }  # fmt: skip


def draw(losses: list[float], true: torch.Tensor, learned: torch.Tensor) -> Image.Image:
    """The loss curve above, the true chair and the network's chair below."""
    chart = line_plot({"loss": (range(len(losses)), losses)}, "Training", "step", "loss", log=True)
    chairs = np.concatenate([shade(true, 240, color=GREY), shade(learned, 240, color=BLUE)])
    sheet = make_sheet([("the true chair, and the chair in the network", chairs)])
    out = Image.new("RGB", (max(chart.width, sheet.width), chart.height + sheet.height), "white")
    out.paste(chart, (0, 0))
    out.paste(sheet, (0, chart.height))
    return out


def check(result: dict) -> None:
    """The network must know the chair."""
    match = result["overlap"]
    assert match > 0.5, f"The overlap with the true chair is {match:.2f}. It must be above 0.50."


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
