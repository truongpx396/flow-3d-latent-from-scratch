"""Lab 4. Run: python labs/lab4_detail_and_materials/run.py"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow3d.core.conventions import cell_centers
from flow3d.core.device import seeded
from flow3d.core.metrics import overlap
from flow3d.core.pictures import make_sheet
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.lighting import color_error, develop, take_photo
from flow3d.simple.toy_furniture import distance, materials, random_furniture
from labs import common

OBJECTS, SIDE, FINE, STEPS, SIZE = 6, 8, 8, 1500, 128


class Detail(torch.nn.Module):
    """One token for each used block, and one small network that reads all of them."""

    def __init__(self, blocks: int):
        super().__init__()
        self.tokens = torch.nn.Parameter(0.1 * torch.randn(blocks, 32))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(32 + 3 + 18, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 4),
        )  # fmt: skip

    def forward(self, block: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        """Distance and color at places from -1 to 1 inside of blocks: (count, 4)."""
        waves = [f(k * place) for k in (1.5, 3.0, 6.0) for f in (torch.sin, torch.cos)]
        return self.net(torch.cat([self.tokens[block], place, *waves], dim=-1))


def trained(model: Detail, objects, cells: torch.Tensor, number, code, keep: Path) -> list[float]:
    """Train the detail, or load it when the same training was done before. Returns the losses."""
    split_up = Path(code.__file__).read_text(encoding="utf-8").split("def fine_points")[0]
    content = Path(__file__).read_bytes() + split_up.split("import torch", 1)[1].encode()
    path = keep / f"detail-{hashlib.sha256(content).hexdigest()[:16]}.safetensors"
    if path.exists():
        saved = load_file(path)
        losses = saved.pop("losses").tolist()
        model.load_state_dict(saved)
        return losses
    print("  training the detail, only once ...")
    optimizer, losses, random = torch.optim.AdamW(model.parameters(), lr=5e-3), [], seeded(3)
    for step in range(STEPS):
        for group in optimizer.param_groups:
            group["lr"] = 5e-3 * min(1, (step + 1) / 20) * (1 - 0.95 * step / STEPS)
        near = cells[torch.randint(0, len(cells), (OBJECTS * 1500,), generator=random)]
        points = (near[:, 1:] + torch.rand(len(near), 3, generator=random)) / SIDE - 0.5
        blocks, place = code.split_up(points, SIDE)
        value = (model(number[near[:, 0], *blocks.T], place) - truth(objects, near[:, 0], points))
        value = value.abs().mean()
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        losses.append(value.item())
    keep.mkdir(parents=True, exist_ok=True)
    save_file({**model.state_dict(), "losses": torch.tensor(losses)}, path)
    return losses


def truth(objects, owner: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """The real distance, in blocks, and the square roots of the real color, for each point."""
    out = torch.zeros(len(points), 4)
    for i in range(OBJECTS):
        mine = owner == i
        one, some = objects[i], points[mine][None]
        color = materials(one, some)[0, :, :3].sqrt()
        out[mine] = torch.cat([distance(one, some)[0, :, None] * SIDE, color], dim=1)
    return out


def experiment(code, keep: Path) -> dict:
    """Learn the detail of six objects by heart. Then build all blocks again from their tokens."""
    torch.manual_seed(0)
    n = SIDE * FINE
    objects = random_furniture(OBJECTS, 20)
    grids = distance(objects, cell_centers(n).view(1, -1, 3).expand(OBJECTS, -1, -1))
    grids = grids.view(OBJECTS, n, n, n)
    cut = grids.view(OBJECTS, SIDE, FINE, SIDE, FINE, SIDE, FINE).permute(0, 1, 3, 5, 2, 4, 6)
    cut = cut.flatten(4)
    used = (cut.abs() < 1.5 / n).any(dim=-1)  # the rough structure, without any mistake
    cells, number = used.nonzero(), used.flatten().cumsum(0).view(used.shape) - 1
    model = Detail(len(cells))
    losses = trained(model, objects, cells, number, code, keep)

    points = code.fine_points(cells[:, 1:], SIDE, FINE)
    with torch.no_grad():
        place = code.inside(points, cells[:, None, 1:], SIDE).flatten(0, 1)
        made = model(torch.arange(len(cells)).repeat_interleave(FINE**3), place)
    blocks = cut.sign() * 0.1  # blocks without surface are only inside or only outside
    blocks[used] = made[:, 0].view(-1, FINE**3) / SIDE
    back = blocks.view(OBJECTS, SIDE, SIDE, SIDE, FINE, FINE, FINE).permute(0, 1, 4, 2, 5, 3, 6)

    def paint(i: int):
        """The learned color at points of object i. Points outside of all blocks are grey."""

        def ask(where: torch.Tensor) -> torch.Tensor:
            blocks, _ = code.split_up(where, SIDE)
            inner = code.inside(where, blocks, SIDE)
            with torch.no_grad():
                color = model(number[i][*blocks.T], inner)[:, 1:].clamp(0, 1) ** 2
            color = torch.where(used[i][*blocks.T][:, None], color, 0.2)
            return torch.cat([color, torch.tensor([0.8, 0.0]).expand(len(where), 2)], dim=1)

        return ask

    return measure(objects, grids, back.reshape(grids.shape), paint, losses)


def measure(objects, grids, made, paint, losses: list[float]) -> dict:
    """The scores and the picture."""

    def real(i: int):
        """The true color, with the same surface as the learned one."""

        def ask(where: torch.Tensor) -> torch.Tensor:
            color = materials(objects[i], where[None])[0, :, :3]
            return torch.cat([color, torch.tensor([0.8, 0.0]).expand(len(where), 2)], dim=1)

        return ask

    true = [take_photo(grid_to_mesh(g), real(i), size=SIZE) for i, g in enumerate(grids)]
    ours = [take_photo(grid_to_mesh(g), paint(i), size=SIZE) for i, g in enumerate(made)]
    match = overlap(made, grids).mean().item()
    error = sum(color_error(a, b) for a, b in zip(true, ours, strict=True)) / OBJECTS
    rows = [("the real objects", np.stack([develop(p).numpy() for p in true])),
            ("built from the tokens", np.stack([develop(p).numpy() for p in ours]))]  # fmt: skip
    return {
        "numbers": {
            "loss, first 20 and last 20 steps": f"{sum(losses[:20]) / 20:.3f} -> "
            f"{sum(losses[-20:]) / 20:.3f}",
            "overlap with the real objects": f"{match:.2f}",
            "color error (below 5 is good)": f"{error:.1f}",
        },
        "match": match,
        "color": error,
        "picture": make_sheet(rows),
    }


def check(result: dict) -> None:
    """The blocks must fit together, in shape and in color."""
    match, color = result["match"], result["color"]
    assert match > 0.85, f"The blocks do not fit: overlap {match:.2f}. It must be above 0.85."
    assert color < 6, f"The shape is right, but the color error is {color:.1f}. It must be below 6."


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
