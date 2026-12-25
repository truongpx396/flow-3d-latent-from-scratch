"""GENERATED from chapters/ch01_training_loop/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

import torch

from flow3d.core.conventions import box_distance, cell_centers
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load
from flow3d.train.loop import train


CHAIR = torch.tensor([
    [[-0.25, -0.05, -0.25], [0.25, 0.03, 0.25]], [[-0.25, 0.03, -0.25], [0.25, 0.50, -0.17]],
    [[-0.25, -0.50, -0.25], [-0.17, -0.05, -0.17]], [[0.17, -0.50, -0.25], [0.25, -0.05, -0.17]],
    [[-0.25, -0.50, 0.17], [-0.17, -0.05, 0.25]], [[0.17, -0.50, 0.17], [0.25, -0.05, 0.25]],
])


def chair_distance(points: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (..., 3) to the chair, shape (...)."""
    return torch.stack([box_distance(points, low, high) for low, high in CHAIR]).amin(dim=0)


class ShapeNet(torch.nn.Module):
    """Stores one shape: a point goes in, its signed distance comes out."""

    def __init__(self, width: int = 120, waves: int = 4):
        super().__init__()
        self.register_buffer("speeds", torch.pi * 2.0 ** torch.arange(waves))
        sizes, layers = [3 + 6 * waves, width, width, width], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
        self.layers = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (batch, 3). Returns distances: (batch,)."""
        angles = (points[:, :, None] * self.speeds).flatten(1)
        return self.layers(torch.cat([points, angles.sin(), angles.cos()], dim=1))[:, 0]


def main(argv: list[str] | None = None):
    """Train a network to store the chair. Returns the network and its losses."""
    parser = argparse.ArgumentParser(description="Store a chair in a small network")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as train.steps=500")
    args = parser.parse_args(argv)
    s = load(args.config, args.changes)
    torch.manual_seed(s.run.seed)
    points = torch.rand(200_000, 3) - 0.5
    near = points[chair_distance(points).abs() < 0.05]
    points = torch.cat([points[: len(near)], near])  # half everywhere, half near the surface
    truth = chair_distance(points)

    def loss(model, step):
        """Average mistake on a batch that depends only on the step."""
        source = torch.Generator().manual_seed(step)
        pick = torch.randint(0, len(points), (s.train.batch_size,), generator=source)
        return (model(points[pick]) - truth[pick]).abs().mean()

    folder = RunFolder.create(s, args.runs)
    folder.set_state("running")
    model = ShapeNet(s.generator.width)
    losses = train(model, loss, s.train.steps, s.optim.lr, folder)
    folder.set_state("done")
    print(f"loss: {losses[0]:.4f} at the start, {losses[-1]:.4f} at the end")
    return model, losses


if __name__ == "__main__":
    main()
