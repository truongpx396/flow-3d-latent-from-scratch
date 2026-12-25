"""GENERATED from chapters/ch05_transformer/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

import torch

from flow3d.core.runs import RunFolder
from flow3d.core.settings import load
from flow3d.flow.guidance import drop_labels
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.nn.dit import DiffusionTransformer
from flow3d.simple.autoencoder import BAND, to_tokens
from flow3d.simple.shapes import FAMILIES, distance_grids, random_shapes
from flow3d.train.loop import train


class LabelModel(torch.nn.Module):
    """The transformer of this chapter, built from a settings file."""

    def __init__(self, s):
        super().__init__()
        g = s.generator
        self.net = DiffusionTransformer(64, g.width, g.layers, g.heads, side=4, labels=5)
        self.clean = g.predict == "clean"

    def forward(self, x, t, label=None):
        """The arrow from noise to data."""
        out = self.net(x, t, label)
        return velocity_from_clean(x, out, t) if self.clean else out


def main(argv: list[str] | None = None) -> torch.nn.Module:
    """Train the model named in a settings file."""
    parser = argparse.ArgumentParser(description="A transformer that makes the shape you ask for")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as generator.predict=velocity")
    args = parser.parse_args(argv)
    s = load(args.config, args.changes)
    shapes = random_shapes(s.data.train_shapes, s.run.seed)
    data = to_tokens(distance_grids(shapes, s.data.grid).clamp(-BAND, BAND) / BAND)
    times = middle_times if s.generator.time_sampling == "middle" else uniform_times

    def loss(model, step):
        """A new batch and new noise, fixed by the step number."""
        torch.manual_seed(s.run.seed * 1_000_003 + step)
        pick = torch.randint(0, len(data), (s.train.batch_size,))
        label = drop_labels(shapes.family[pick], len(FAMILIES), s.condition.drop_rate)
        return flow_loss(model, data[pick], label, t=times(len(pick)))

    torch.manual_seed(s.run.seed)
    model, folder = LabelModel(s), RunFolder.create(s, args.runs)
    folder.set_state("running")
    losses = train(model, loss, s.train.steps, s.optim.lr, folder)
    folder.set_state("done")
    print(f"loss {losses[0]:.2f} at the start, {losses[-1]:.2f} at the end: {folder.path}")
    return model


if __name__ == "__main__":
    main()
