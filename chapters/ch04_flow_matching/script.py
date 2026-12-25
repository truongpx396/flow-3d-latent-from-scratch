"""GENERATED from chapters/ch04_flow_matching/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

import torch

from flow3d.core import stages
from flow3d.core.fit import fit
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import heun
from flow3d.flow.time_sampling import middle_times
from flow3d.simple.generator import TokenTransformer


class ShapeModel(torch.nn.Module):
    """A small transformer that guesses clean shapes, and answers with arrows."""

    def __init__(self, settings):
        super().__init__()
        g = settings.generator
        self.net = TokenTransformer(64, 64, g.width, g.layers, g.heads)

    def forward(self, x, t, condition=None):
        """x: (batch, 64 blocks, 64 numbers). t: (batch,). Returns arrows shaped like x."""
        return velocity_from_clean(x, self.net(x, t), t)


def main(argv: list[str] | None = None):
    """Train on small 3D grids. Returns the new shapes and the training shapes."""
    parser = argparse.ArgumentParser(description="Flow matching on small 3D grids")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as train.steps=100")
    args = parser.parse_args(argv)
    settings = load(args.config, args.changes)
    torch.manual_seed(settings.run.seed)
    shapes = stages.build("shape_source", settings.data.source, settings).items("train")
    coder = stages.build("autoencoder", "simple", settings)
    tokens = coder.encode(shapes).tokens  # (1000, 64, 64)

    def loss(model, step):
        """The loss on a random batch of shapes."""
        batch = tokens[torch.randint(0, len(tokens), (settings.train.batch_size,))]
        return flow_loss(model, batch, t=middle_times(len(batch)))

    folder = RunFolder.create(settings, args.runs)
    folder.set_state("running")
    model = fit(folder, "generator", ShapeModel(settings), loss, settings,
                settings.train.steps, "formula-shapes")
    folder.set_state("done")
    noise = torch.randn(8, 64, 64, generator=torch.Generator().manual_seed(4))
    made = coder.decode(stages.Latent(heun(model, noise, settings.sample.steps)))
    return made.values, shapes.values


if __name__ == "__main__":
    main()
