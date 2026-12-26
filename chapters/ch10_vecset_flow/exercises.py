# %% [markdown]
# # Exercises: new shapes from sets of vectors
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.models.vecset_flow import vectors_now
from flow3d.nn.attention import attention

# %% [markdown]
# ## ch10.e1 (warm-up): one step by hand
#
# A set has three tokens: 0, 3 and 9. Every token moves toward the average of the set. You take one step of 0.5. Where are the tokens afterwards?
#
# <details><summary>Hint</summary>
#
# The average is 4. A step of 0.5 brings every token halfway there.
#
# </details>


# %%
def e1() -> list[float]:
    """The three tokens after the step, in the same order."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Work it out with tensors."""
    tokens = torch.tensor([0.0, 3.0, 9.0])
    right = tokens + 0.5 * (tokens.mean() - tokens)
    assert torch.allclose(torch.tensor(answer()), right), "First the average, then half the way."


# %% [markdown]
# ## ch10.e2 (warm-up): the work of a growing set
#
# Attention compares every vector with every other one. So a step with 128 vectors makes 128 · 128 comparisons. A training has 1,000 steps: 500 with 128 vectors, 250 with 256, and 250 with 512.
#
# Return the comparisons of this training, divided by the comparisons of 1,000 steps with 512 vectors.
#
# <details><summary>Hint</summary>
#
# Compare each count with 512 first. 128 vectors need one sixteenth of the comparisons.
#
# </details>


# %%
def e2() -> float:
    """The share of the work that is left, between 0 and 1."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Add up every step."""
    counts = [vectors_now(step / 1000, 128, 512) for step in range(1000)]
    right = sum(c * c for c in counts) / (1000 * 512**2)
    assert abs(answer() - right) < 1e-3, "Weigh each part by its share of the steps."


# %% [markdown]
# ## ch10.e3 (core): fixed against growing at the same cost
#
# In the lesson, both trainings had the same number of *steps*. A fairer question is this one: what do you get for the same *cost*?
#
# A growing training starts with `few` vectors, and `steps` steps are planned. Take the time of a step as proportional to its number of vectors. How many steps with `many` vectors cost the same? Round down. Use `vectors_now`.
#
# Then try it for real: set `generator.grow_from=0` and your number for `train.steps` in the script of this chapter.
#
# <details><summary>Hint</summary>
#
# Add up the number of vectors of all steps. Then divide by `many`.
#
# </details>


# %%
def e3(few: int, many: int, steps: int) -> int:
    """Steps with all vectors that cost as much as the growing training."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """The sizes of this chapter, a larger set, and no growth at all."""
    assert answer(16, 64, 1000) == 500, "16, 32 and 64 vectors: 500, 250 and 250 steps."
    assert answer(128, 512, 1000) == 500, "The same share as before."
    assert answer(64, 64, 700) == 700, "Without growth, nothing is saved."
    assert answer(8, 64, 1000) < 500, "A longer way up saves more."


# %% [markdown]
# ## ch10.e4 (core): who peeks at the order?
#
# Three networks take tokens (batch, count, channels) and return tokens of the same shape. A good one gives shuffled answers for shuffled tokens. Return the names of all networks that use the order.
#
# <details><summary>Hint</summary>
#
# Pick a random `order`. For a good network, `net(x)[:, order]` equals `net(x[:, order])`.
#
# </details>


# %%
def e4(networks: dict) -> set[str]:
    """Names of the networks that use the order of the tokens."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """One adds positions, one smooths over neighbors, and one is fine."""
    torch.manual_seed(0)
    place, pull = torch.randn(1, 7, 4), torch.randn(4, 4)
    networks = {
        "looks at all": lambda x: attention(x @ pull, x, x)[0],
        "adds positions": lambda x: attention((x + place[:, : x.shape[1]]) @ pull, x, x)[0],
        "smooths neighbors": lambda x: (x + x.roll(1, dims=1)) / 2,
        "thinks alone": lambda x: (x @ pull).tanh(),
    }
    assert answer(networks) == {"adds positions", "smooths neighbors"}, "Shuffle and compare."


# %% [markdown]
# ## ch10.e5 (stretch): the average of a set with padding
#
# Many models end with the average of all tokens. Write it for a batch with padding. `real` is `True` for real tokens. A set without any real token must give zeros, and no `nan`.
#
# <details><summary>Hint</summary>
#
# Multiply the tokens by the mask, add them up, and divide by the number of real tokens. `clamp(min=1)` avoids a division by zero.
#
# </details>


# %%
def e5(tokens: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Average of the real tokens: (batch, count, channels) to (batch, channels)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Different sizes, wild padding, and an empty set."""
    torch.manual_seed(0)
    tokens, real = torch.randn(3, 5, 2), torch.zeros(3, 5, dtype=torch.bool)
    real[0, :], real[1, :2] = True, True
    tokens[~real] = 1000.0
    found = answer(tokens, real)
    assert found.shape == (3, 2), "Return one row for each set."
    assert torch.allclose(found[0], tokens[0].mean(0)), "The full set is wrong."
    assert torch.allclose(found[1], tokens[1, :2].mean(0)), "Padding got into the average."
    assert (found[2] == 0).all(), "An empty set must give zeros."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch10.e1": lambda: check_e1(e1),
            "ch10.e2": lambda: check_e2(e2),
            "ch10.e3": lambda: check_e3(e3),
            "ch10.e4": lambda: check_e4(e4),
            "ch10.e5": lambda: check_e5(e5),
        }
    )
