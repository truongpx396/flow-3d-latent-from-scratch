# %% [markdown]
# # Exercises: flow matching
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %% [markdown]
# ## Tools for the checks
#
# These lines load the lesson's code and one problem with a known answer. You do not need to change them.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.flow.sampler import euler, heun

NOISE = torch.linspace(-2, 2, 41, dtype=torch.float64)[:, None]
EXACT = 3 + 0.5 * NOISE


def bell_velocity(x, t, condition=None):
    """The exact arrows for bell-curve data with average 3 and spread 0.5."""
    t = t[:, None]
    slope = (0.25 * t - (1 - t)) / ((1 - t) ** 2 + 0.25 * t**2)
    return 3 + slope * (x - 3 * t)


# %% [markdown]
# ## ch04.e1 (warm-up): four steps on paper
#
# The noise point is (8, 0) and the data point is (0, 4). Walk from noise to data in 4 equal steps. Return the place after each step as a list of 4 pairs.
#
# <details><summary>Hint</summary>
#
# First find the arrow, data minus noise. One step is a quarter of it.
#
# </details>


# %%
def e1() -> list[tuple[float, float]]:
    """The four places, worked out on paper."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compare with the exact places."""
    places = [tuple(p) for p in answer()]
    assert len(places) == 4, "There should be 4 places."
    assert places[-1] == (0, 4), "The last step must arrive at the data point."
    assert places == [(6, 1), (4, 2), (2, 3), (0, 4)], "Check the length of one step."


# %% [markdown]
# ## ch04.e2 (core): swap the direction of time
#
# Start at a data point and follow the arrows backwards, from `t = 1` to `t = 0`. Where do you arrive? Write the walk, then explain the result in one sentence.
#
# <details><summary>Hint</summary>
#
# Take the arrow at the later time of each step, and subtract it instead of adding it. The first step uses `t = 1`.
#
# </details>


# %%
def e2(model, data: torch.Tensor, steps: int) -> torch.Tensor:
    """Walk from data back to noise. Same shapes as `euler`."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Going back from the exact end points must give the noise again."""
    back = answer(bell_velocity, EXACT, 400)
    assert back.shape == EXACT.shape, "Keep the shape of the data."
    assert (back - NOISE).abs().max() < 0.05, "You should arrive at the noise you started from."


# %% [markdown]
# ## ch04.e3 (core): as few steps as possible
#
# Looks at the network cost time. Find the smallest number of steps from the list whose largest error is below the limit. Return `None` when no number is good enough.
#
# <details><summary>Hint</summary>
#
# Go through the list from small to large, and return at the first success. The error is `(made - EXACT).abs().max()`.
#
# </details>


# %%
def e3(sampler, choices: list[int], limit: float) -> int | None:
    """The smallest good number of steps for a sampler."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Compare with the table of errors in the lesson."""
    choices = [2, 4, 8, 16, 32, 64]
    assert answer(euler, choices, 0.05) == 32, "Euler needs 32 steps for an error below 0.05."
    assert answer(heun, choices, 0.05) == 8, "Heun needs 8 steps for an error below 0.05."
    assert answer(euler, choices, 1e-9) is None, "Return None when nothing is good enough."


# %% [markdown]
# ## ch04.e4 (stretch): steps of different sizes
#
# Write an Euler sampler that visits the times you give it. `times` starts at 0 and ends at 1. Then try to beat equal steps with your own choice of 9 times.
#
# <details><summary>Hint</summary>
#
# Go through pairs of neighbors: `zip(times[:-1], times[1:])`. The step length is their difference. Where do the arrows change the most? Take smaller steps there.
#
# </details>


# %%
def e4(model, noise: torch.Tensor, times: list[float]) -> torch.Tensor:
    """Euler's method with your own times."""
    raise NotImplementedError


def e4_times() -> list[float]:
    """Nine times from 0 to 1 that beat equal steps."""
    raise NotImplementedError


def check_e4(answer, own_times) -> None:
    """Equal times must agree with `euler`, and the learner's times must do better."""
    even = [i / 8 for i in range(9)]
    same = euler(bell_velocity, NOISE, 8)
    assert torch.allclose(answer(bell_velocity, NOISE, even), same), "Equal times must match euler."
    times = own_times()
    assert len(times) == 9 and times[0] == 0 and times[-1] == 1, "Use 9 times from 0 to 1."
    error = (answer(bell_velocity, NOISE, times) - EXACT).abs().max()
    assert error < (same - EXACT).abs().max(), "Equal steps are still better. Move your times."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch04.e1": lambda: check_e1(e1),
            "ch04.e2": lambda: check_e2(e2),
            "ch04.e3": lambda: check_e3(e3),
            "ch04.e4": lambda: check_e4(e4, e4_times),
        }
    )
