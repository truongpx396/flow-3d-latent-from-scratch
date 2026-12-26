"""Lab 6. Run: python labs/lab6_going_pro/run.py"""

import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow3d.core.metrics import nearest_training_shape
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.stages import GridField, Latent, build
from flow3d.simple.shapes import distance_grids, random_shapes
from labs import common
from labs.lab2_generative_core.run import KINDS, SETTINGS, trained


def half(flow, saved: dict, seed: int, keep: Path, name: str) -> list[float]:
    """Train the flow model for one half of the run. Returns the losses."""
    tokens = saved["tokens"]
    content = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()  # other latents, new training
    torch.manual_seed(seed)

    def loss() -> torch.Tensor:
        """How wrong the arrows are for a random batch of latents."""
        return flow.loss(Latent(tokens[torch.randint(0, len(tokens), (64,))]))

    return trained(flow, loss, 300, 2e-3, keep, f"lab6 {name} {content}")


def experiment(code, keep: Path) -> dict:
    """Train a generator with a break in the middle, and make shapes before and after it."""
    torch.manual_seed(0)
    autoencoder = build("autoencoder", "dense", SETTINGS)
    autoencoder.kl_weight = 1e-5  # a weak pull to the center, as in large autoencoders
    flow = build("generator", "dense_flow", SETTINGS)
    train = distance_grids(random_shapes(1500, 0, KINDS), 32)
    keep.mkdir(parents=True, exist_ok=True)

    def squeeze_loss() -> torch.Tensor:
        """How badly the autoencoder rebuilds a random batch of shapes."""
        return autoencoder.loss(GridField(train[torch.randint(0, len(train), (16,))]))

    def make(saved: dict) -> torch.Tensor:
        """64 new shapes, always from the same noise."""
        tokens = flow.sample(None, seed=0, count=64).tokens * saved["std"] + saved["mean"]
        return autoencoder.decode(Latent(tokens)).values

    trained(autoencoder, squeeze_loss, 250, 3e-3, keep, "lab6")
    with torch.no_grad():
        saved = code.first_start(autoencoder, train, keep / "latents.safetensors")
    before = half(flow, saved, 1, keep, "before")
    with torch.no_grad():
        first = make(saved)
    # Here the computer stops. The second start knows only what is in the files.
    saved = code.go_on(keep / "latents.safetensors")
    after = half(flow, saved, 2, keep, "after")
    with torch.no_grad():
        second = make(saved)
    return measure(train, first, second, before, after)


def measure(train, first, second, before: list[float], after: list[float]) -> dict:
    """The scores and the picture."""
    scores = [nearest_training_shape(shapes, train)[0] for shapes in (first, second)]
    good = [(score > 0.8).float().mean().item() for score in scores]
    loss = [sum(part) / 20 for part in (before[-20:], after[:20], after[-20:])]
    rows = [("real shapes", shade(train[:7], 100, color=GREY)),
            ("new shapes before the break", shade(first[:7], 100, color=BLUE)),
            ("new shapes from the same noise, at the end",
             shade(second[:7], 100, color=BLUE))]  # fmt: skip
    return {
        "numbers": {"loss before the break": f"{loss[0]:.2f}",
                    "loss after the break, first 20 and last 20 steps":
                        f"{loss[1]:.2f} -> {loss[2]:.2f}",
                    "good shapes before the break": f"{good[0]:.0%}",
                    "good shapes at the end": f"{good[1]:.0%}"},
        "good": good,
        "loss": loss[:2],
        "picture": make_sheet(rows),
    }  # fmt: skip


def check(result: dict) -> None:
    """A break must not change the task, and more training must not make the shapes worse."""
    (before, end), (old, new) = result["good"], result["loss"]
    assert end > 0.8 and new < 2 * old, (
        f"{end:.0%} of the shapes look real at the end, and {before:.0%} did before the break. "
        f"The end must be above 80%. At the break, the loss went from {old:.2f} to {new:.2f}. "
        "It must not even double."
    )


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
