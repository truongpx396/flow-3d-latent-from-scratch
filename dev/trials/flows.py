"""Trial flow models (T104): first the rough structure, then the detail, both from one photo.

    python dev/trials/flows.py structure --check             # learn one batch, a few minutes
    python dev/trials/flows.py save                          # stage S3: latents and features
    python dev/trials/flows.py structure --hours 6           # stage S4
    python dev/trials/flows.py detail --hours 8              # stage S5
    python dev/trials/flows.py sample --count 50             # shapes and the human test

Start the same command again to continue a stopped run. Use the same --detail, --groups and
--name as for the autoencoders.
"""

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

from dev.trials import autoencoders, common
from dev.trials.autoencoders import CHANNELS, full_cells, neighbors, one_list
from dev.trials.data import (
    ANGLE,
    DISTANCE,
    FIRST_CAMERA,
    FOLDER,
    GROUPS,
    SIDE,
    band_to_grid,
    load_object,
    ready,
)
from dev.trials.image_features import WIDTH as IMAGE_WIDTH
from dev.trials.image_features import load_encoder, on_grey
from flow3d.core.conventions import Mesh, linear_to_srgb
from flow3d.core.device import pick_device, seeded, set_seed
from flow3d.core.human_test import make_page, read_items
from flow3d.core.surface import grid_to_mesh
from flow3d.flow.paths import mix, velocity_target
from flow3d.flow.time_sampling import middle_times
from flow3d.geometry.render import render
from flow3d.nn.conditioning import Clock

HIDE_PHOTO = 0.1  # share of training samples without a photo, needed for guidance
SIZES = {"trial": (576, 12), "check": (192, 4)}  # width and layers: 63 million weights, or 2


# ---------------------------------------------------------------------------------- model


def turns(cells: torch.Tensor, size: int = 64) -> torch.Tensor:
    """Rotary positions: an angle for each cell (batch, tokens, 3) and each pair of numbers."""
    each = size // 6  # pairs per axis. What is left over does not turn.
    speeds = 100.0 ** -(torch.arange(each, device=cells.device) / each)
    angle = (cells.float()[..., None] * speeds).flatten(-2)
    return F.pad(angle, (0, size // 2 - 3 * each))


def turn(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of numbers. x: (batch, heads, tokens, size)."""
    a, b = x.chunk(2, -1)
    cos, sin = angle.cos()[:, None], angle.sin()[:, None]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).type_as(x)


class FlowBlock(nn.Module):
    """Look at other cells, look at the photo, then think. The time steers each step."""

    def __init__(self, width: int):
        super().__init__()
        self.heads = width // 64
        self.norm1, self.norm3 = (nn.LayerNorm(width, elementwise_affine=False) for _ in range(2))
        self.ask, self.join = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.even_q, self.even_k = nn.RMSNorm(64), nn.RMSNorm(64)  # keeps attention stable
        self.norm2, self.photo_ask = nn.LayerNorm(width), nn.Linear(width, width)
        self.photo_tell = nn.Linear(IMAGE_WIDTH, 2 * width)
        self.photo_join = nn.Linear(width, width)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.steer = nn.Parameter(torch.zeros(6, width))
        nn.init.zeros_(self.photo_join.weight)
        nn.init.zeros_(self.photo_join.bias)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, tokens, width) to (batch, heads, tokens, 64)."""
        return x.unflatten(-1, (self.heads, 64)).transpose(1, 2)

    def forward(self, x, steer, angle, mask, photo) -> torch.Tensor:
        """steer: (batch, 6, width). mask: (batch, 1, 1, tokens), False for filling, or None."""
        numbers = (steer + self.steer)[:, None].unbind(2)
        scale1, shift1, gate1, scale2, shift2, gate2 = numbers
        q, k, v = map(self.split, self.ask(self.norm1(x) * (1 + scale1) + shift1).chunk(3, -1))
        q, k = turn(self.even_q(q), angle), turn(self.even_k(k), angle)
        seen = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + gate1 * self.join(seen.transpose(1, 2).flatten(2))
        k, v = map(self.split, self.photo_tell(photo).chunk(2, -1))
        seen = F.scaled_dot_product_attention(self.split(self.photo_ask(self.norm2(x))), k, v)
        x = x + self.photo_join(seen.transpose(1, 2).flatten(2))
        return x + gate2 * self.think(self.norm3(x) * (1 + scale2) + shift2)


class FlowModel(nn.Module):
    """The arrow from noise to data for each token, given its cell, the time and a photo."""

    def __init__(self, width: int, layers: int):
        super().__init__()
        self.enter, self.clock = nn.Linear(CHANNELS, width), Clock(width)
        self.steer = nn.Linear(width, 6 * width)  # shared by all blocks, to save weights
        self.no_photo = nn.Parameter(torch.zeros(1, 1, IMAGE_WIDTH))
        self.blocks = nn.ModuleList(FlowBlock(width) for _ in range(layers))
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, CHANNELS)
        for part in (self.steer, self.leave):
            nn.init.zeros_(part.weight)
            nn.init.zeros_(part.bias)

    def forward(self, x, t, cells, mask, photo, hide=None) -> torch.Tensor:
        """x: (batch, tokens, channels). cells: (batch, tokens, 3). hide: (batch,) or None."""
        if hide is not None:
            photo = torch.where(hide[:, None, None], self.no_photo.type_as(photo), photo)
        steer = self.steer(F.silu(self.clock(t))).unflatten(-1, (6, -1))
        angle, x = turns(cells), self.enter(x)
        mask = None if mask is None else mask[:, None, None]
        for block in self.blocks:
            x = block(x, steer, angle, mask, photo)
        return self.leave(self.norm(x))


def flow_loss(model: nn.Module, batch: tuple) -> torch.Tensor:
    """How wrong the arrows are at random times, only for real tokens."""
    data, cells, mask, photo = batch
    noise, t = torch.randn_like(data), middle_times(len(data), data.device)
    hide = torch.rand(len(data), device=data.device) < HIDE_PHOTO
    guess = model(mix(noise, data, t), t, cells, mask, photo, hide).float()
    error = (guess - velocity_target(noise, data)).square().mean(-1)
    return error.mean() if mask is None else (error * mask).sum() / mask.sum()


@torch.no_grad()
def generate(model, cells, mask, photo, seed: int, steps: int = 25, guidance: float = 3.0):
    """Walk from noise to data, and follow the photo more strongly than the model does alone."""
    shape = (*cells.shape[:2], CHANNELS)
    x = torch.randn(shape, generator=seeded(seed, 5)).to(cells.device)
    twice = torch.cat([cells, cells])
    masks = None if mask is None else torch.cat([mask, mask])
    hide = torch.arange(2 * len(x), device=x.device) >= len(x)
    for i in range(steps):
        t = torch.full((2 * len(x),), i / steps, device=x.device)
        both = model(torch.cat([x, x]), t, twice, masks, torch.cat([photo, photo]), hide)
        with_photo, without = both.float().chunk(2)
        x = x + (without + guidance * (with_photo - without)) / steps
    return x


# ---------------------------------------------------------------------------------- data


def pad(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Lists of different length as one block, and which places are real (None: all of them)."""
    longest = max(len(r) for r in rows)
    block = torch.stack([F.pad(r, (0, 0, 0, longest - len(r))) for r in rows])
    if all(len(r) == longest for r in rows):
        return block, None
    counts = torch.tensor([len(r) for r in rows])
    return block, torch.arange(longest)[None] < counts[:, None]


class Latents:
    """Saved latents and photo features of the training objects, kept in memory."""

    def __init__(self, files: list[Path], stage: str, scale: dict, most_tokens: int):
        self.rows = []
        for file in files:
            saved = load_file(str(file))
            name = "rough" if stage == "structure" else "fine"
            mean, spread = scale[f"{name}_mean"], scale[f"{name}_spread"]
            cells = every_cell() if stage == "structure" else saved["cells"].long()
            if len(cells) <= most_tokens:
                tokens = (saved[name].float() - mean) / spread
                self.rows.append((tokens, cells, saved["photos"]))
        if not self.rows:
            raise SystemExit("no usable latents: run the save stage first")
        self.rows.sort(key=lambda row: len(row[0]))  # objects of similar size stand together

    def batch(self, budget: int, device) -> tuple:
        """Random objects of similar size, with at most `budget` tokens together."""
        last = int(torch.randint(len(self.rows), (1,)))
        count = max(1, budget // len(self.rows[last][0]))
        if len(self.rows[0][0]) == len(self.rows[-1][0]):  # all equal: mix freely
            chosen = [self.rows[i] for i in torch.randint(len(self.rows), (count,)).tolist()]
        else:
            low = max(0, last - 4 * count)
            picks = torch.randint(low, last + 1, (count - 1,)).tolist()
            chosen = [self.rows[i] for i in [last, *picks]]
        return self.collate(chosen, device)

    @staticmethod
    def collate(rows: list, device) -> tuple:
        """Tokens, cells, mask and one random photo for each object."""
        tokens, mask = pad([row[0] for row in rows])
        cells, _ = pad([row[1] for row in rows])
        views = [row[2][int(torch.randint(len(row[2]), (1,)))] for row in rows]
        mask = None if mask is None else mask.to(device)
        photos = torch.stack(views).to(device).float()
        return tokens.to(device), cells.to(device), mask, photos


def every_cell() -> torch.Tensor:
    """The cells of the 8 x 8 x 8 structure tokens, in the order of `StructureAutoencoder`."""
    return torch.cartesian_prod(*[torch.arange(8)] * 3)


@torch.no_grad()
def save_latents(folder: Path, out: Path, rough, fine, encoder, detail: int, rows, device) -> None:
    """Stage S3: codes and photo features of all objects, and the scale of the codes."""
    out.mkdir(parents=True, exist_ok=True)
    start, sums = time.perf_counter(), {}
    for i, row in enumerate(rows, start=1):
        path = out / f"{row.id}.safetensors"
        if not path.exists():
            saved = load_object(folder, row.id)
            cells, band = saved[f"cells_{detail}"], saved[f"band_{detail}"]
            values, near, _, _ = one_list([(cells, band)], detail // SIDE, device)
            with common.autocast(device):
                full = full_cells([cells], detail // SIDE, device)
                tensors = {
                    "rough": rough.encode(full)[0][0],
                    "fine": fine.encode(values, near)[0],
                    "photos": encoder(on_grey(saved["views"]).to(device)),
                }
            tensors = {k: v.half().cpu().contiguous() for k, v in tensors.items()}
            partial = path.with_suffix(".partial")
            save_file(tensors | {"cells": cells}, str(partial))
            os.replace(partial, path)
        if row.split == "train":  # the scale must not know the test objects
            tokens = load_file(str(path))
            for name in ("rough", "fine"):
                x = tokens[name].double()
                part = torch.stack(
                    [torch.full((CHANNELS,), float(len(x))), x.sum(0), (x**2).sum(0)]
                )
                sums[name] = sums.get(name, 0) + part
        if i % max(1, len(rows) // 10) == 0:
            print(f"  {i}/{len(rows)} in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    scale = {}
    for name, (count, total, squares) in sums.items():
        mean = total / count
        scale[f"{name}_mean"] = mean.float()
        scale[f"{name}_spread"] = (squares / count - mean**2).clamp(min=1e-12).sqrt().float()
    save_file(scale, str(out / "scale.st"))


# ---------------------------------------------------------------------------------- shapes


@torch.no_grad()
def photos_to_grids(photos, parts: dict, scale: dict, detail: int, seed: int = 0) -> list:
    """The whole chain: photo features (batch, 261, 384) to distance grids, or None for nothing."""
    m, device = detail // SIDE, photos.device
    places = every_cell().to(device).expand(len(photos), -1, -1)
    codes = generate(parts["structure"], places, None, photos, seed)
    codes = codes * scale["rough_spread"].to(device) + scale["rough_mean"].to(device)
    full, grids = parts["rough"].decode(codes) > 0, []
    for i, one in enumerate(full):
        cells = torch.nonzero(one)
        if not len(cells):
            grids.append(None)
            continue
        tokens = generate(parts["detail"], cells[None], None, photos[i : i + 1], seed + i + 1)[0]
        tokens = tokens * scale["fine_spread"].to(device) + scale["fine_mean"].to(device)
        near = neighbors(cells, torch.zeros(len(cells), dtype=torch.long, device=device), m)
        values = parts["fine"].decode(tokens, near).clamp(-1, 1)
        grids.append(band_to_grid(cells.cpu(), values, m))
    return grids


def picture_of(grid: torch.Tensor | None, size: int = 320) -> Image.Image:
    """The shape from the camera of the first photo. White when nothing came out."""
    mesh = Mesh(torch.zeros(0, 3).numpy(), torch.zeros(0, 3).long().numpy())
    if grid is not None:
        mesh = grid_to_mesh(grid)
    if not len(mesh.faces):
        return Image.new("RGB", (size, size), "white")
    seen = render(mesh, size, *FIRST_CAMERA, DISTANCE, ANGLE)
    color = torch.where(seen["mask"][..., None], linear_to_srgb(seen["color"]), 1.0)
    return Image.fromarray((color * 255).round().byte().numpy())


def write_human_test(out: Path, folder: Path, rows, chosen, grids: list, count: int) -> Path:
    """Photos of all test objects, pictures of the generated shapes, and the page."""
    (out / "photos").mkdir(parents=True, exist_ok=True)
    (out / "renders").mkdir(exist_ok=True)
    made = dict(zip([row.id for row in chosen], grids, strict=True))
    with open(out / "items.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "group", "shape", "photo", "render"])
        for row in rows:
            view = load_object(folder, row.id)["views"][0]  # the same camera for all objects
            photo = Image.fromarray(view.numpy(), "RGBA")
            photo.save(out / "photos" / f"{row.id}.png")
            place = ""
            if row.id in made:
                place = f"renders/{row.id}.png"
                picture_of(made[row.id]).save(out / place)
            writer.writerow([row.id, row.group, row.twin, f"photos/{row.id}.png", place])
    return make_page(read_items(out / "items.csv"), out / "page", count)


def spread_over_groups(rows: list, count: int) -> list:
    """The first objects of each group by turns, each shape only once."""
    turn_of, seen, places = Counter(), set(), []
    for row in rows:
        if row.twin not in seen:
            seen.add(row.twin)
            places.append((turn_of[row.group], row))
            turn_of[row.group] += 1
    return [row for _, row in sorted(places, key=lambda pair: pair[0])][:count]


# ---------------------------------------------------------------------------------- check


def check_one_batch(stage: str, folder: Path, detail: int, device, steps: int = 1000) -> dict:
    """Learn four objects by heart, from made-up codes and real photos.

    No trained autoencoder exists yet, so each object gets waves with its own random directions.
    Like real codes, they change smoothly from cell to cell and have a spread of 1. The model must
    bring back the right codes from the photo alone.
    """
    rows = [row for row in ready(folder, "train") if row.group in GROUPS][:4]
    encoder, device_rows = load_encoder(folder, device), []
    for i, row in enumerate(rows):
        saved = load_object(folder, row.id)
        cells = every_cell() if stage == "structure" else saved[f"cells_{detail}"].long()
        cells = cells[:: max(1, len(cells) // 700)]  # enough to test, and quick on a laptop
        ways = torch.randn(4, CHANNELS, generator=seeded(i, 6))
        wave = cells / cells.max() * 3 @ ways[:3] + 3 * ways[3]
        tokens = wave.sin() * 2**0.5
        photo = encoder(on_grey(saved["views"][:1]).to(device)).cpu()
        device_rows.append((tokens, cells, photo))
    set_seed(0)
    batch = Latents.collate(device_rows, device)
    model = FlowModel(*SIZES["check"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = 2e-3 * min(1, (step + 1) / 30) * (1 - 0.95 * step / steps)
        optimizer.zero_grad()
        loss = flow_loss(model, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    data, cells, mask, photo = batch
    made = generate(model.eval(), cells, mask, photo, seed=1, guidance=1.0)
    real = torch.ones_like(data[..., 0], dtype=torch.bool) if mask is None else mask
    other = data.roll(1, 0)  # the codes of the next object, which should not fit
    both = real & real.roll(1, 0)
    return {
        "loss": loss.item(),
        "error": (made - data)[real].square().mean().sqrt().item(),
        "error_to_another_object": (made - other)[both].square().mean().sqrt().item(),
    }


def can_learn(stage: str, folder: Path, detail: int, device) -> bool:
    """Run the one-batch check, and tell what came out."""
    result = check_one_batch(stage, folder, detail, device)
    passed = result["error"] < 0.3 and result["error_to_another_object"] > 1
    print(f"one-batch check {'passed' if passed else 'FAILED'}: {result}")
    return passed


# ---------------------------------------------------------------------------------- stages


def main() -> int:
    """Check, prepare, train or sample."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("save", "structure", "detail", "sample"))
    parser.add_argument("--check", action="store_true", help="only learn one batch by heart")
    parser.add_argument("--hours", type=float, help="time for training")
    parser.add_argument("--tokens", type=int, default=32768, help="tokens per training step")
    parser.add_argument("--most-tokens", type=int, default=8192, help="skip larger objects")
    parser.add_argument("--count", type=int, default=50, help="shapes for the human test")
    parser.add_argument("--detail", type=int, choices=(256, 128), default=256)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--data", type=Path, default=FOLDER)
    parser.add_argument("--name", default="trial")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = pick_device(args.device)
    name = f"{args.name}-{args.stage}-flow"
    if args.check:
        return 0 if can_learn(args.stage, args.data, args.detail, device) else 1
    torch.set_float32_matmul_precision("high")
    names = {
        "rough": f"{args.name}-structure-autoencoder",
        "fine": f"{args.name}-shape-autoencoder",
    }
    for needed in names.values():
        common.must_have_passed(needed)
    latents = args.data / f"latents-{args.name}"
    if args.stage in ("structure", "detail"):
        if args.hours is None:
            parser.error("add --hours, or --check")
        if not common.started(name) and not can_learn(args.stage, args.data, args.detail, device):
            return 1  # a full run would be a waste
        rows = ready(args.data, "train", args.groups)
        scale = load_file(str(latents / "scale.st"))
        files = [latents / f"{row.id}.safetensors" for row in rows]
        saved = Latents(files, args.stage, scale, args.most_tokens)
        print(f"{len(saved.rows)} of {len(rows)} objects have at most {args.most_tokens} tokens")
        set_seed(0)
        model = FlowModel(*SIZES["trial"]).to(device)

        def loss(model: nn.Module, step: int) -> torch.Tensor:
            with common.autocast(device):
                return flow_loss(model, saved.batch(args.tokens, device))

        run = common.train(name, model, loss, args.hours, lr=2e-4, check=False)
        each = args.tokens // 512 if args.stage == "structure" else None
        seen = f", {run.settings.train.steps * each} samples" if each else ""
        print(f"{run.settings.train.steps} steps{seen}")
        return 0
    kinds = {"rough": "structure", "fine": "shape"}
    parts = {
        part: common.load_trained(needed, autoencoders.make_model(kinds[part], args.detail)).to(
            device
        )
        for part, needed in names.items()
    }
    encoder = load_encoder(args.data, device)
    if args.stage == "save":
        rows = ready(args.data, None, args.groups)
        save_latents(
            args.data, latents, parts["rough"], parts["fine"], encoder, args.detail, rows, device
        )
        return 0
    for stage in ("structure", "detail"):
        model = FlowModel(*SIZES["trial"])
        parts[stage] = common.load_trained(f"{args.name}-{stage}-flow", model).to(device)
    rows = ready(args.data, "test", args.groups)
    chosen = spread_over_groups(rows, args.count)
    scale, grids = load_file(str(latents / "scale.st")), []
    start = time.perf_counter()
    for i, row in enumerate(chosen):
        view = load_object(args.data, row.id)["views"][:1]
        with common.autocast(device):
            photo = encoder(on_grey(view).to(device)).float()
            grids += photos_to_grids(photo, parts, scale, args.detail, seed=1000 * i)
    print(f"{(time.perf_counter() - start) / len(chosen):.1f} s per shape")
    out = common.RUNS / f"{args.name}-human-test"
    page = write_human_test(out, args.data, rows, chosen, grids, len(chosen))
    print(f"send {page} to people, then: python -m flow3d.core.human_test score {page.parent} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
