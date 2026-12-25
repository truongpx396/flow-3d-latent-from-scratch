"""Lab 2. Run: python labs/lab2_generative_core/run.py"""

import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import flow3d.models.dense_autoencoder  # noqa: F401  (makes the names "dense" and "dense_flow" known)
import flow3d.models.dense_flow  # noqa: F401
from flow3d.core.metrics import nearest_training_shape, overlap, overlap_matrix
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, Latent, build
from flow3d.simple.shapes import distance_grids, random_shapes
from labs import common

KINDS = ("sphere", "box", "cylinder")
SETTINGS = from_dict({  # milestone M2 from chapter 07, with smaller networks
    "run": {"seed": 0},
    "data": {"grid": 32},
    "autoencoder": {"name": "dense", "latent_tokens": 64, "latent_channels": 8, "width": 16},
    "generator": {"name": "dense_flow", "width": 96, "layers": 3, "heads": 4,
                  "predict": "velocity"},
    "sample": {"steps": 25},
})


def trained(model, loss, steps: int, peak: float, keep: Path, key: str) -> list[float]:
    """Train a model, or load it when the same training was done before. Returns the losses."""
    made_by = hashlib.sha256(Path(__file__).read_bytes() + key.encode()).hexdigest()[:16]
    path = keep / f"{type(model).__name__}-{made_by}.safetensors"
    if path.exists():
        saved = load_file(path)
        losses = saved.pop("losses").tolist()
        model.load_state_dict(saved)
        return losses
    print(f"  training the {type(model).__name__}, only once ...")
    optimizer, losses = torch.optim.AdamW(model.parameters(), lr=peak), []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = peak * min(1, (step + 1) / 20) * (1 - 0.9 * step / steps)
        value = loss()
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(value.item())
    keep.mkdir(parents=True, exist_ok=True)
    save_file({**model.state_dict(), "losses": torch.tensor(losses)}, path)
    return losses


def experiment(code, keep: Path) -> dict:
    """Train both parts of M2, join them with the learner's code, and make new shapes."""
    torch.manual_seed(0)
    autoencoder = build("autoencoder", "dense", SETTINGS)
    flow = build("generator", "dense_flow", SETTINGS)
    train = distance_grids(random_shapes(1500, 0, KINDS), 32)
    test = distance_grids(random_shapes(64, 1, KINDS), 32)

    def shapes() -> GridField:
        """A random batch of training shapes."""
        return GridField(train[torch.randint(0, len(train), (16,))])

    trained(autoencoder, lambda: autoencoder.loss(shapes()), 250, 3e-3, keep, "")
    with torch.no_grad():
        scaled, mean, std = code.shrink(autoencoder, train)
    content = hashlib.sha256(scaled.numpy().tobytes()).hexdigest()  # new latents, new training

    def flow_loss() -> torch.Tensor:
        """How wrong the arrows are for a random batch of latents."""
        return flow.loss(Latent(scaled[torch.randint(0, len(scaled), (64,))]))

    losses = trained(flow, flow_loss, 400, 2e-3, keep, content)
    with torch.no_grad():
        rebuilt = autoencoder.decode(autoencoder.encode(GridField(test))).values
        made = code.make_shapes(autoencoder, flow, mean, std, 64)
    return measure(train, test, rebuilt, made, losses)


def measure(train, test, rebuilt, made, losses: list[float]) -> dict:
    """The scores and the picture."""
    good = (nearest_training_shape(made, train)[0] > 0.8).float().mean().item()
    pairs = overlap_matrix(made, made)
    alike = ((pairs.sum() - pairs.trace()) / (len(made) * (len(made) - 1))).item()
    whole = overlap(rebuilt, test).mean().item()
    rows = [("unseen shapes", shade(test[:7], 100, color=GREY)),
            ("the same shapes, squeezed and rebuilt by the autoencoder", shade(rebuilt[:7], 100)),
            ("new shapes from noise", shade(made[:7], 100, color=BLUE))]  # fmt: skip
    return {
        "numbers": {"flow loss, first 20 and last 20 steps":
                        f"{sum(losses[:20]) / 20:.2f} -> {sum(losses[-20:]) / 20:.2f}",
                    "overlap of rebuilt shapes": f"{whole:.2f}",
                    "new shapes close to a real one": f"{good:.0%}",
                    "overlap of two new shapes": f"{alike:.2f}"},
        "good": good,
        "alike": alike,
        "picture": make_sheet(rows),
    }  # fmt: skip


def check(result: dict) -> None:
    """New shapes must look like real ones, and they must differ from each other."""
    good, alike = result["good"], result["alike"]
    assert alike < 0.75, (
        f"All new shapes are nearly the same: two of them overlap {alike:.2f}. "
        "It must be below 0.75."
    )
    assert good > 0.4, f"Only {good:.0%} of the new shapes look real. It must be above 40%."


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
