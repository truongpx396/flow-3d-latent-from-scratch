# %% [markdown]
# # Exercises: the 3D speedrun
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.device import seeded
from flow3d.core.exercises import check_all

# %% [markdown]
# ## ch23.e1 (warm-up): what is left?
#
# You rent a card for a run with several stages. You get the planned hours of each stage, the price of one hour, and the two limits. Return the spare hours: how much longer may the run take before it breaks the first limit?
#
# <details><summary>Hint</summary>
#
# The money also gives a number of hours: divide it by the price. The smaller of both numbers is the real limit.
#
# </details>


# %%
def e1(plan: dict[str, float], usd_per_hour: float, max_hours: float, max_usd: float) -> float:
    """Spare hours. Negative when the plan does not fit."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Once the time decides, and once the money."""
    ours = {"S0": 0.25, "S1": 1, "S2": 5, "S3": 1, "S4": 6, "S5": 8, "S7": 0.75}
    assert abs(answer(ours, 0.5, 24, 50) - 2) < 1e-6, "With a cheap card, only the time counts."
    assert abs(answer(ours, 2.5, 24, 50) + 2) < 1e-6, "US$50 buys only 20 hours at US$2.50."


# %% [markdown]
# ## ch23.e2 (warm-up): find the weakest stage
#
# A finished model has an F-score of 0.60 for new shapes. Which stage should you improve? Three tests help:
#
# - `packed`: the F-score when a real shape only goes through the shape autoencoder.
# - `true_rough`: the F-score when the detail generator gets the *true* rough structure.
# - `full`: the F-score of the whole system.
#
# Each test adds one more part that can fail. Return the stage that loses the most: "S2", "S5" or "S4".
#
# <details><summary>Hint</summary>
#
# A perfect system has 1.00. How much is lost from 1.00 to `packed`? From `packed` to `true_rough`? And from there to `full`?
#
# </details>


# %%
def e2(packed: float, true_rough: float, full: float) -> str:
    """The stage with the largest loss: "S2", "S5" or "S4"."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Each stage is the weakest one once."""
    assert answer(0.95, 0.90, 0.60) == "S4", "Only the new rough structure makes it bad here."
    assert answer(0.95, 0.65, 0.60) == "S5", "The detail is bad, even inside a true structure."
    assert answer(0.55, 0.52, 0.50) == "S2", "Nothing can be better than the autoencoder."


# %% [markdown]
# ## ch23.e3 (core): pack a flat world
#
# In "Work it out on paper", four neighbors share one wide token. Write both directions for a full picture of `side` × `side` places:
#
# - `pack` turns (side, side, channels) into (side/2, side/2, 4 · channels). The seats come in the order (0, 0), (0, 1), (1, 0), (1, 1).
# - `unpack` goes back, and loses nothing.
#
# <details><summary>Hint</summary>
#
# Use `reshape` to split each side into (side/2, 2). Then `permute` brings both 2s next to each other. For `unpack`, do the same steps backward.
#
# </details>


# %%
def e3_pack(x: torch.Tensor) -> torch.Tensor:
    """(side, side, channels) to (side/2, side/2, 4 * channels)."""
    raise NotImplementedError


def e3_unpack(x: torch.Tensor) -> torch.Tensor:
    """(side/2, side/2, 4 * channels) to (side, side, channels)."""
    raise NotImplementedError


def check_e3(pack, unpack) -> None:
    """The order of the seats, and the way back."""
    small = torch.arange(16).reshape(4, 4, 1)
    wide = pack(small)
    assert tuple(wide.shape) == (2, 2, 4), "Half as many places per side, four times the channels."
    assert wide[0, 1].tolist() == [2, 3, 6, 7], "Read the 2 x 2 places row by row."
    x = torch.randn(6, 6, 5, generator=seeded(0))
    assert torch.equal(unpack(pack(x)), x), "Going there and back must change nothing."


# %% [markdown]
# ## ch23.e4 (core): the card is too slow
#
# You measured the real hours of every stage on your card, and the sum is too high. Data, autoencoders and report stay as they are. Only the two generators, S4 and S5, get fewer steps, and both lose the same share. Return the new number of steps for both, rounded down, so that `spare` hours stay free. Raise a `ValueError` when even no steps at all would not help.
#
# <details><summary>Hint</summary>
#
# First find the hours that remain for both generators together. Divide this by the hours that they need now. This share is the same for both.
#
# </details>


# %%
def e4(hours: dict, steps: dict, limit: float, spare: float) -> dict[str, int]:
    """New steps for "S4" and "S5"."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Half of the time, enough time, and no time."""
    hours = {"S0": 1.0, "S2": 7.0, "S4": 12.0, "S5": 16.0, "S7": 0.0}
    steps = {"S4": 60_000, "S5": 80_001}
    new = answer(hours, steps, 24, 2)
    assert new == {"S4": 30_000, "S5": 40_000}, "14 hours remain for 28 hours of work."
    plenty = answer(hours, steps, 100, 2)
    assert plenty == steps, "When everything fits, change nothing."
    try:
        answer(hours, steps, 9, 2)
    except ValueError:
        return
    raise AssertionError("The other stages alone need more than 7 hours. Raise a ValueError.")


# %% [markdown]
# ## ch23.e5 (stretch): improve one stage, and prove it
#
# A friend trained the shape autoencoder (S2) with these settings, and is not happy: `optim.name=adamw` and `optim.lr=1e-3`. Find changes that give a better autoencoder with **the same number of steps** and **at most the same number of weights**.
#
# Your proof must be fair. The check trains both versions with two different seeds, and measures them on shapes that no training has seen. Your version must win both times, by at least 10%. This takes about half a minute.
#
# <details><summary>Hint</summary>
#
# Chapter 08 compared optimizers, and showed that each one needs its own learning rate. The recipe in `speedrun/configs/` is also a good place to look.
#
# </details>


# %%
def e5() -> list[str]:
    """Changes such as "optim.lr=0.002"."""
    raise NotImplementedError


def unseen_error(changes: list[str], seed: int) -> tuple[float, int]:
    """Train the shape autoencoder with a few steps. Its error on unseen shapes, and its weights."""
    import tempfile
    from pathlib import Path

    from flow3d.cli.speedrun import recipe
    from flow3d.core.pipeline import Pipeline
    from flow3d.core.runs import RunFolder

    fair = ["train.autoencoder_steps=30", "train.batch_size=4", "train.overfit_first=false"]
    fair += ["data.train_shapes=64", "data.test_shapes=16", f"run.seed={seed}"]
    with tempfile.TemporaryDirectory() as runs:
        folder = RunFolder.create(recipe("smoke", changes=(*changes, *fair)), Path(runs))
        pipeline = Pipeline(folder, "cpu", say=lambda text: None)
        pipeline.train_autoencoder()
        with torch.no_grad():
            error = pipeline.autoencoder.loss(pipeline.items("test")).item()
    return error, sum(w.numel() for w in pipeline.autoencoder.parameters())


def check_e5(answer) -> None:
    """Better with both seeds, and not larger."""
    changes = answer()
    for seed in (1, 2):
        old, weights = unseen_error(["optim.name=adamw", "optim.lr=1e-3"], seed)
        new, size = unseen_error(changes, seed)
        assert size <= weights, "Your autoencoder has more weights. That is not a fair test."
        assert new < 0.9 * old, f"Seed {seed}: your error is {new:.3f}, and the old one {old:.3f}."


# %% [markdown]
# ## Check your answers
#
# Run this cell as often as you like.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch23.e1": lambda: check_e1(e1),
            "ch23.e2": lambda: check_e2(e2),
            "ch23.e3": lambda: check_e3(e3_pack, e3_unpack),
            "ch23.e4": lambda: check_e4(e4),
            "ch23.e5": lambda: check_e5(e5),
        }
    )
