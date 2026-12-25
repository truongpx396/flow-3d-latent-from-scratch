"""Lab 3. Run: python labs/lab3_photo_to_3d/run.py"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import flow3d.simple  # noqa: F401  (makes the name "simple" known)
from flow3d.core.metrics import overlap, overlap_matrix
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, Latent, build
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import euler
from flow3d.nn.set_transformer import SetTransformer
from flow3d.simple.shapes import distance_grids, random_shapes
from labs import common

SETTINGS = from_dict({"run": {"seed": 0}, "data": {"grid": 32}})
TRAIN, SHOWN, STEPS, SIZE = 1200, 7, 500, 100


class Follower(torch.nn.Module):
    """A small flow model that looks at the tokens of a photo."""

    def __init__(self, tokens: int, channels: int):
        super().__init__()
        self.place = torch.nn.Parameter(0.5 * torch.randn(1, tokens, 128))
        self.where = torch.nn.Parameter(0.5 * torch.randn(1, 64, 128))
        self.enter = torch.nn.Linear(16, 128)
        self.net = SetTransformer(channels, 128, 3, 4, other=128)

    def forward(self, x: torch.Tensor, t: torch.Tensor, photo: torch.Tensor) -> torch.Tensor:
        """The arrow from noise to data, for the shape in the photo."""
        clean = self.net(x, t, self.enter(photo) + self.where, place=self.place)
        return velocity_from_clean(x, clean, t)


def objects(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Simple shapes as distance grids, and one small photo of each."""
    grids = distance_grids(random_shapes(count, seed), 32)
    photos = torch.from_numpy(shade(grids, 32, color=BLUE)).permute(0, 3, 1, 2)
    return grids, photos


def trained(model, data: torch.Tensor, photos: torch.Tensor, keep: Path) -> list[float]:
    """Train the model, or load it when the same training was done before. Returns the losses."""
    content = Path(__file__).read_bytes() + data.numpy().tobytes() + photos.numpy().tobytes()
    path = keep / f"follower-{hashlib.sha256(content).hexdigest()[:16]}.safetensors"
    if path.exists():
        saved = load_file(path)
        losses = saved.pop("losses").tolist()
        model.load_state_dict(saved)
        return losses
    print("  training the generator, only once ...")
    optimizer, losses = torch.optim.AdamW(model.parameters(), lr=2e-3), []
    for step in range(STEPS):
        for group in optimizer.param_groups:
            group["lr"] = 2e-3 * min(1, (step + 1) / 20) * (1 - 0.95 * step / STEPS)
        pick = torch.randint(0, len(data), (32,))
        value = flow_loss(model, data[pick], photos[pick])
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(value.item())
    keep.mkdir(parents=True, exist_ok=True)
    save_file({**model.state_dict(), "losses": torch.tensor(losses)}, path)
    return losses


def experiment(code, keep: Path) -> dict:
    """Train with many photos. Then ask for unseen objects: all photos at once, and one by one."""
    torch.manual_seed(0)
    train, train_photos = objects(TRAIN, 0)
    test, photos = objects(64, 1)
    coder = build("autoencoder", "simple", SETTINGS)
    latents = coder.encode(GridField(train)).tokens
    model = Follower(*latents.shape[1:])
    reader = code.PhotoReader(train_photos)
    losses = trained(model, latents, reader.read(train_photos), keep)

    @torch.no_grad()
    def make(tokens: torch.Tensor) -> torch.Tensor:
        """One shape for each photo."""
        noise = torch.randn(len(tokens), *latents.shape[1:], generator=torch.manual_seed(5))
        return coder.decode(Latent(euler(model, noise, 20, tokens))).values

    together = make(reader.read(photos))
    alone = make(torch.cat([reader.read(photo[None]) for photo in photos]))
    return measure(test, photos, together, alone, losses)


def measure(test, photos, together, alone, losses: list[float]) -> dict:
    """The scores and the picture."""
    match = {name: overlap(made, test).mean().item() for name, made in
             (("together", together), ("alone", alone))}  # fmt: skip
    pairs = overlap_matrix(alone, alone)
    alike = ((pairs.sum() - pairs.trace()) / (len(alone) * (len(alone) - 1))).item()
    seen = torch.nn.functional.interpolate(photos[:SHOWN].float(), (SIZE, SIZE))
    seen = seen.permute(0, 2, 3, 1).numpy().astype(np.uint8)
    rows = [("photos of unseen objects", seen),
            ("the real shapes", shade(test[:SHOWN], SIZE, color=GREY)),
            ("made from all photos at once", shade(together[:SHOWN], SIZE)),
            ("made from one photo at a time", shade(alone[:SHOWN], SIZE, color=BLUE))]  # fmt: skip
    return {
        "numbers": {"loss, first 20 and last 20 steps":
                        f"{sum(losses[:20]) / 20:.2f} -> {sum(losses[-20:]) / 20:.2f}",
                    "match with the photo, all photos at once": f"{match['together']:.2f}",
                    "match with the photo, one photo at a time": f"{match['alone']:.2f}",
                    "overlap of two shapes, one photo at a time": f"{alike:.2f}"},
        "match": match,
        "picture": make_sheet(rows),
    }  # fmt: skip


def check(result: dict) -> None:
    """One photo must work as well as many photos together."""
    alone, together = result["match"]["alone"], result["match"]["together"]
    assert together > 0.4, f"The model does not follow its photos: match {together:.2f}, not 0.4."
    assert alone > together - 0.03, (
        f"With one photo at a time, the match is only {alone:.2f}. "
        f"With all photos at once, it is {together:.2f}. Both must be about the same."
    )


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
