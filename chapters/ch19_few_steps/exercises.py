# %% [markdown]
# # Exercises: fewer steps
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch
import torch.nn as nn
from flow3d.distill.landmarks import walk_with_landmarks

from flow3d.core.device import set_seed
from flow3d.core.exercises import check_all

# %% [markdown]
# ## ch19.e1 (warm-up): the arrows of a student
#
# A teacher takes equal steps with the given arrows. A student covers the same path in `jumps` equal jumps. Return the arrow of each jump. The number of steps is a multiple of the number of jumps.
#
# <details><summary>Hint</summary>
#
# In "Work it out on paper", the arrows 4 and 2 became 3, and 1 and 1 became 1. What do you call this kind of number?
#
# </details>


# %%
def e1(arrows: list[float], jumps: int) -> list[float]:
    """The student's arrows, one for each jump."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The example of the lesson, and a longer one."""
    assert list(answer([4.0, 2.0, 1.0, 1.0], 2)) == [3.0, 1.0], "This is the example on paper."
    ours = answer([6.0, 3.0, 0.0, 1.0, 1.0, 4.0], 1)
    assert list(ours) == [2.5], "One jump must cover the whole path."


# %% [markdown]
# ## ch19.e2 (warm-up): count the looks
#
# How often does each model look at its network for *one* shape?
#
# - "plain": 25 Euler steps, no photo.
# - "guided": 25 Euler steps with a photo and guidance.
# - "heun": 10 steps with Heun's method from chapter 04, no photo.
# - "student": a student with 4 jumps, copied from the guided model.
#
# <details><summary>Hint</summary>
#
# Heun looks twice per step. But read the end of the function `heun` in chapter 04: what does the last step do?
#
# </details>


# %%
def e2() -> dict[str, int]:
    """The number of looks for "plain", "guided", "heun" and "student"."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Only the looks count, not the steps."""
    ours = answer()
    assert ours["plain"] == 25, "One look per step."
    assert ours["guided"] == 50, "Guidance asks with and without the photo."
    assert ours["heun"] == 19, "Two looks per step, but the last step needs only one."
    assert ours["student"] == 4, "The guidance is baked in."


# %% [markdown]
# ## ch19.e3 (core): choose from a plot
#
# You have measured one model with several step counts. For each count, you know the seconds for one shape and the quality, where more is better. Choose the number of steps for your users: the *fastest* setting whose quality is at most `loss` below the best one.
#
# <details><summary>Hint</summary>
#
# In the plot, draw a flat line a little below the highest point. Which point above this line is furthest to the left?
#
# </details>


# %%
def e3(measured: dict[int, tuple[float, float]], loss: float) -> int:
    """The number of steps. measured: {steps: (seconds, quality)}."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """A curve that gets flat, and one lucky point in the middle."""
    curve = {1: (0.02, 0.41), 2: (0.03, 0.66), 4: (0.05, 0.83), 8: (0.09, 0.90),
             16: (0.17, 0.92), 32: (0.33, 0.92)}  # fmt: skip
    assert answer(curve, 0.02) == 8, "8 steps are almost as good as 32."
    assert answer(curve, 0.10) == 4, "Now 4 steps are good enough."
    assert answer(curve, 0.0) == 16, "16 and 32 steps are equally good, and 16 is faster."


# %% [markdown]
# ## ch19.e4 (core): how fast can it get?
#
# The generator of a model needs `generator` seconds with `old` looks at the network. The decoder needs `decoder` seconds. Now a student needs only `new` looks of the same length. How many times faster is the *whole* model?
#
# <details><summary>Hint</summary>
#
# First calculate the new time of the generator. Then compare the two sums.
#
# </details>


# %%
def e4(generator: float, decoder: float, old: int, new: int) -> float:
    """The old time divided by the new time."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """With and without a slow decoder."""
    assert abs(answer(5.0, 0.0, 100, 4) - 25) < 1e-6, "Without a decoder, only the looks count."
    assert abs(answer(5.0, 1.0, 100, 4) - 5) < 1e-6, "6 seconds become 1.2 seconds."


# %% [markdown]
# ## ch19.e5 (stretch): a student becomes a teacher
#
# You have a student with 4 jumps, given as `arrow(x, t)`. Train `model` so that it needs only 2 jumps. Start from the given noise. The model is a small network that you call as `model(x, t)`. Return it after the training.
#
# <details><summary>Hint</summary>
#
# `walk_with_landmarks` works with any arrow. A walk with 4 steps and 2 jumps gives you the lessons. Then repeat about 1,000 times: loss with `jump_loss`, `backward`, one step of Adam.
#
# </details>


# %%
def e5(arrow, model: nn.Module, noise: torch.Tensor) -> nn.Module:
    """The trained model with 2 jumps."""
    raise NotImplementedError


class SmallNet(nn.Module):
    """Guesses an arrow for one number from its place and the time."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                    nn.Linear(64, 1))  # fmt: skip

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1), t: (batch,)."""
        return self.layers(torch.cat([x, t[:, None]], dim=1))


def check_e5(answer) -> None:
    """Both must arrive at the same places."""

    def arrow(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Pulls every number toward 1 or -1, more strongly at the end."""
        return (x.sign() - x) * (0.5 + t[:, None])

    set_seed(0)
    model = answer(arrow, SmallNet(), torch.randn(4000, 1))
    test = torch.randn(1000, 1)
    test = test[test.abs().squeeze(1) > 0.2]  # close to 0, both sides are nearly equal
    with torch.no_grad():
        goal = walk_with_landmarks(arrow, test, 4, 1)[:, -1]
        ours = walk_with_landmarks(model, test, 2, 1)[:, -1]
    assert (ours - goal).abs().mean() < 0.05, "The new student ends in other places."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch19.e1": lambda: check_e1(e1),
            "ch19.e2": lambda: check_e2(e2),
            "ch19.e3": lambda: check_e3(e3),
            "ch19.e4": lambda: check_e4(e4),
            "ch19.e5": lambda: check_e5(e5),
        }
    )
