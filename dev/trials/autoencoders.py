"""Trial autoencoders (T103): one for the rough structure, one for the fine shape.

    python dev/trials/autoencoders.py structure --check      # learn one object, a few minutes
    python dev/trials/autoencoders.py structure --hours 1    # stage S1
    python dev/trials/autoencoders.py shape --hours 5        # stage S2

Start the same command again to continue a stopped run. `--detail 128` and `--groups chair sofa
table` are the two fallback steps of research R8.

The structure says which coarse cells hold surface. The shape says what is inside these cells.
Each stage ends with a score on test objects. The flow models refuse to start below the target.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dev.trials import common
from dev.trials.data import FOLDER, SIDE, band_to_grid, load_object, ready
from flow3d.core.device import pick_device, set_seed
from flow3d.core.metrics import shape_scores
from flow3d.models.dense_autoencoder import pull_to_center
from flow3d.nn.attention import Attention
from flow3d.nn.positions import grid_positions

CHANNELS = 16  # numbers per token, for both models
KL_WEIGHT = 1e-3
# Averages over test objects. SC-007 asks for 0.95 at 2% of the object's size. Knowing only the
# cells, without anything inside, already gives about 0.52. So we also ask for a score at 0.5%,
# or 1.3 fine cells, where the cells alone give 0.03.
TARGETS = {"structure": {"overlap": 0.95}, "shape": {"fscore_2%": 0.95, "fscore_0.5%": 0.90}}


# ---------------------------------------------------------------------------------- structure


class Look(nn.Module):
    """A plain transformer block: look around, then think."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1, self.look = nn.LayerNorm(width), Attention(width, width // 64)
        self.norm2 = nn.LayerNorm(width)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, width)."""
        x = x + self.look(self.norm1(x))
        return x + self.think(self.norm2(x))


class StructureAutoencoder(nn.Module):
    """Full or empty cells (batch, m, m, m) to 8 x 8 x 8 tokens, and back."""

    def __init__(self, m: int, width: int = 384, layers: int = 4):
        super().__init__()
        self.patch = m // 8
        self.enter = nn.Linear(self.patch**3, width)
        self.encoder = nn.Sequential(*[Look(width) for _ in range(layers)])
        self.squeeze = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * CHANNELS))
        self.open = nn.Linear(CHANNELS, width)
        self.decoder = nn.Sequential(*[Look(width) for _ in range(layers + 2)])
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.patch**3))
        self.register_buffer("place", grid_positions(8, width))

    def encode(self, full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Middle and spread of the codes, each (batch, 512, channels)."""
        p = self.patch
        cut = full.float().unfold(1, p, p).unfold(2, p, p).unfold(3, p, p)
        x = self.enter(cut.flatten(4).flatten(1, 3) * 2 - 1) + self.place
        mean, log_var = self.squeeze(self.encoder(x)).chunk(2, -1)
        return mean, log_var.clamp(-10, 5)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """A number for each cell (batch, m, m, m). Above zero means that it holds surface."""
        x, p = self.leave(self.decoder(self.open(codes) + self.place)), self.patch
        x = x.view(-1, 8, 8, 8, p, p, p).permute(0, 1, 4, 2, 5, 3, 6)
        return x.reshape(-1, 8 * p, 8 * p, 8 * p)

    def loss(self, full: torch.Tensor) -> torch.Tensor:
        """Rebuilding error plus a little KL."""
        mean, log_var = self.encode(full)
        guess = self.decode(mean + torch.randn_like(mean) * (log_var / 2).exp())
        error = F.binary_cross_entropy_with_logits(guess.float(), full.float())
        return error + KL_WEIGHT * pull_to_center(mean.float(), log_var.float())


def full_cells(cells: list[torch.Tensor], m: int, device) -> torch.Tensor:
    """Lists of cells (K, 3) as yes-or-no grids (batch, m, m, m)."""
    out = torch.zeros(len(cells), m, m, m, dtype=torch.bool)
    for grid, some in zip(out, cells, strict=True):
        grid[tuple(some.long().T)] = True
    return out.to(device)


# ---------------------------------------------------------------------------------- shape


def neighbors(cells: torch.Tensor, owner: torch.Tensor, m: int) -> torch.Tensor:
    """For each cell: its own row and the rows of its six neighbors, (N, 7).

    A missing neighbor gets row N. `owner` says which object a cell belongs to.
    """
    steps = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        device=cells.device,
    )
    wide = m + 2  # one empty layer on each side, so that no step can leave the numbering
    numbers = torch.tensor([wide * wide, wide, 1], device=cells.device)
    key = owner * wide**3 + ((cells + 1) * numbers).sum(-1)
    order = key.argsort()
    wanted = key[:, None] + (steps * numbers).sum(-1)
    spot = torch.searchsorted(key[order], wanted).clamp(max=len(key) - 1)
    row = order[spot]
    return torch.where(key[row] == wanted, row, len(key))


class Mix(nn.Module):
    """Mix each token with its six neighbors, one channel at a time, then think."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.share = nn.Parameter(torch.randn(7, width) * 0.1)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def mix(self, x: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """The same as a 3D convolution with a plus-shaped kernel, only on cells that exist."""
        return (F.pad(x, (0, 0, 0, 1))[near] * self.share).sum(1)

    def forward(self, x: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """x: (N, width), all objects of a batch in one long list. near: (N, 7)."""
        x = x + self.mix(self.norm1(x), near)
        return x + self.think(self.norm2(x))


class ShapeAutoencoder(nn.Module):
    """The 512 distances in each cell to one token, and back. Neighbors help each other."""

    def __init__(self, width: int = 384, layers: int = 4):
        super().__init__()
        self.enter = nn.Linear(SIDE**3, width)
        self.encoder = nn.ModuleList(Mix(width) for _ in range(layers))
        self.squeeze = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * CHANNELS))
        self.open = nn.Linear(CHANNELS, width)
        self.decoder = nn.ModuleList(Mix(width) for _ in range(layers + 4))
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, SIDE**3))

    def encode(self, values: torch.Tensor, near: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Middle and spread of the codes, each (N, channels). `values` (N, 512) are in -1..1."""
        x = self.enter(values)
        for block in self.encoder:
            x = block(x, near)
        mean, log_var = self.squeeze(x).chunk(2, -1)
        return mean, log_var.clamp(-10, 5)

    def decode(self, codes: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """The distances (N, 512) again."""
        x = self.open(codes)
        for block in self.decoder:
            x = block(x, near)
        return self.leave(x)

    def loss(self, values: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """Rebuilding error, five times as strong next to the surface, plus a little KL."""
        mean, log_var = self.encode(values, near)
        guess = self.decode(mean + torch.randn_like(mean) * (log_var / 2).exp(), near).float()
        weight = 1 + 4 * (values.abs() < 0.25)  # within one fine cell
        error = (weight * (guess - values).abs()).sum() / weight.sum()
        return error + KL_WEIGHT * pull_to_center(mean.float(), log_var.float())


def one_list(objects: list[tuple[torch.Tensor, torch.Tensor]], m: int, device) -> tuple:
    """Cells and bands of several objects as one long list: values, near, cells, owner."""
    cells = torch.cat([c for c, _ in objects]).to(device).long()
    values = torch.cat([v for _, v in objects]).to(device).float() / 127
    counts = torch.tensor([len(c) for c, _ in objects])
    owner = torch.repeat_interleave(torch.arange(len(objects)), counts).to(device)
    return values, neighbors(cells, owner, m), cells, owner


# ---------------------------------------------------------------------------------- stages


def load_shapes(folder: Path, split: str, groups, detail: int, limit: int | None = None) -> list:
    """(cells, band) of every prepared object of a split."""
    rows = ready(folder, split, groups)[:limit]
    if not rows:
        raise SystemExit(f"no prepared {split} objects in {folder}: run dev/trials/data.py first")
    every = (load_object(folder, row.id) for row in rows)
    return [(o[f"cells_{detail}"], o[f"band_{detail}"]) for o in every]


def make_model(stage: str, detail: int) -> nn.Module:
    """An untrained autoencoder."""
    return StructureAutoencoder(detail // SIDE) if stage == "structure" else ShapeAutoencoder()


def make_loss(stage: str, objects: list, detail: int, device, batch: int):
    """A function that picks a random batch and returns its loss."""
    m = detail // SIDE

    def loss(model: nn.Module, step: int) -> torch.Tensor:
        chosen = [objects[i] for i in torch.randint(len(objects), (batch,)).tolist()]
        with common.autocast(device):
            if stage == "structure":
                return model.loss(full_cells([c for c, _ in chosen], m, device))
            values, near, _, _ = one_list(chosen, m, device)
            return model.loss(values, near)

    return loss


@torch.no_grad()
def scores(stage: str, model: nn.Module, objects: list, detail: int, device) -> dict[str, float]:
    """Average scores of rebuilt objects."""
    m, rows = detail // SIDE, []
    for cells, band in objects:
        if stage == "structure":
            full = full_cells([cells], m, device)
            guess = model.decode(model.encode(full)[0]) > 0
            shared, joined = (full & guess).sum().item(), (full | guess).sum().item()
            lost = (full & ~guess).sum().item() / full.sum().item()
            rows.append({"overlap": shared / joined, "lost_cells": lost})
            continue
        values, near, _, _ = one_list([(cells, band)], m, device)
        guess = model.decode(model.encode(values, near)[0], near)
        real, rebuilt = band_to_grid(cells, values, m), band_to_grid(cells, guess, m)
        fine = shape_scores(real, rebuilt, dense=300_000, tolerance=0.005)
        rough = shape_scores(real, rebuilt, tolerance=0.02)
        rows.append(
            {
                "fscore_2%": rough["fscore"],
                "fscore_0.5%": fine["fscore"],
                "normal_error_deg": fine["normal_error_deg"],
            }
        )
    return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


def meets_target(stage: str, result: dict[str, float]) -> bool:
    """True when every score reaches its target."""
    return all(result[name] >= least for name, least in TARGETS[stage].items())


def check_one_object(stage: str, objects: list, detail: int, device, steps: int = 400) -> dict:
    """Learn a single object by heart. A model that cannot do this has a bug."""
    set_seed(0)
    model = make_model(stage, detail).to(device)
    loss = make_loss(stage, objects[:1], detail, device, batch=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * min(1, (step + 1) / 20) * (1 - 0.95 * step / steps)
        optimizer.zero_grad()
        value = loss(model, step)
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return scores(stage, model.eval(), objects[:1], detail, device) | {"loss": value.item()}


def main() -> int:
    """Check, train and score one autoencoder."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=list(TARGETS))
    parser.add_argument("--check", action="store_true", help="only learn one object by heart")
    parser.add_argument("--hours", type=float, help="time for training")
    parser.add_argument("--batch", type=int, help="objects per step")
    parser.add_argument("--detail", type=int, choices=(256, 128), default=256)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--data", type=Path, default=FOLDER)
    parser.add_argument("--name", default="trial")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = pick_device(args.device)
    if args.check:
        objects = load_shapes(args.data, "train", args.groups, args.detail, limit=1)
        result = check_one_object(args.stage, objects, args.detail, device)
        passed = meets_target(args.stage, result)
        print(f"one-object check {'passed' if passed else 'FAILED'}: {result}")
        return 0 if passed else 1
    if args.hours is None:
        parser.error("add --hours, or --check")
    torch.set_float32_matmul_precision("high")
    set_seed(0)
    model = make_model(args.stage, args.detail).to(device)
    batch = args.batch or {"structure": 64, "shape": 12}[args.stage]
    objects = load_shapes(args.data, "train", args.groups, args.detail)
    name = f"{args.name}-{args.stage}-autoencoder"
    loss = make_loss(args.stage, objects, args.detail, device, batch)
    common.train(name, model, loss, args.hours, lr=3e-4, check=True)
    tests = load_shapes(args.data, "test", args.groups, args.detail, limit=100)
    result = scores(args.stage, model.eval(), tests, args.detail, device)
    passed = meets_target(args.stage, result)
    common.save_scores(name, result | {"test_objects": len(tests)}, passed)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
