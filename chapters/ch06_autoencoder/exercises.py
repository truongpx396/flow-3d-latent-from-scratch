# %% [markdown]
# # Exercises: your first 3D autoencoder
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right. The third task trains small models and needs about one minute.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all
from flow3d.core.plots import line_plot
from flow3d.core.show import show
from flow3d.simple.shapes import distance_grids, random_shapes

# %% [markdown]
# ## ch06.e1 (warm-up): squeeze and rebuild by hand
#
# The pattern is (2, 1, 2). The encoder multiplies with it, adds up and divides by 9. The decoder multiplies the code with the pattern. Return the code and the rebuilt row for (4, 2, 1).
#
# <details><summary>Hint</summary>
#
# The code is (4 · 2 + 2 · 1 + 1 · 2) / 9.
#
# </details>


# %%
def e1() -> tuple[float, list[float]]:
    """The code, and the rebuilt row."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compare with the calculation."""
    code, back = answer()
    pattern = torch.tensor([2.0, 1, 2])
    right = (torch.tensor([4.0, 2, 1]) @ pattern / 9).item()
    assert abs(code - right) < 0.01, "The code is not right yet."
    assert torch.allclose(torch.tensor(back).float(), right * pattern, atol=0.02)


# %% [markdown]
# ## ch06.e2 (warm-up): how strong is the squeeze?
#
# A grid has `n` cells per side. The latent has `tokens` tokens with `channels` numbers each. By which factor does the latent need fewer numbers?
#
# <details><summary>Hint</summary>
#
# Divide the numbers of the grid by the numbers of the latent.
#
# </details>


# %%
def e2(n: int, tokens: int, channels: int) -> float:
    """Numbers before, divided by numbers after."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """This chapter, and a large model."""
    assert answer(32, 64, 8) == 64, "32,768 numbers become 512."
    assert abs(answer(256, 4096, 16) - 256) < 1e-6


# %% [markdown]
# ## ch06.e3 (core): the size of the latent
#
# Here is a tiny autoencoder for flat pictures of shapes: slices through the middle, 16 × 16 cells. Train it with 1, 2, 4 and 16 numbers in the latent. Return a dictionary with the error for unseen shapes, such as `{1: 0.31, 2: ...}`. The check draws the curve for you.
#
# Then think about it: which size would you give to a generator?
#
# <details><summary>Hint</summary>
#
# Call `train_tiny(size)` for each size. It returns the error on unseen shapes.
#
# </details>


# %%
def slices(count: int, seed: int) -> torch.Tensor:
    """Middle slices of random shapes, scaled to [-1, 1], as rows of 256 numbers."""
    grids = distance_grids(random_shapes(count, seed), 16)
    return (grids[:, :, :, 8] / 0.25).clamp(-1, 1).flatten(1)


def train_tiny(size: int, steps: int = 600) -> float:
    """Train with `size` numbers in the latent. Returns the error on unseen shapes."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, size),
        nn.Linear(size, 128), nn.SiLU(), nn.Linear(128, 256),
    )
    optimizer, data = torch.optim.AdamW(model.parameters(), lr=3e-3), slices(2000, 0)
    for _ in range(steps):
        batch = data[torch.randint(0, 2000, (64,))]
        loss = (model(batch) - batch).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    test = slices(200, 1)
    with torch.no_grad():
        return (model(test) - test).abs().mean().item()


# %% [markdown]
# Now your part: call it for the four sizes.


# %%
def e3() -> dict[int, float]:
    """The error on unseen shapes for the latent sizes 1, 2, 4 and 16."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """More room must help, but less and less."""
    errors = answer()
    assert sorted(errors) == [1, 2, 4, 16], "Use the sizes 1, 2, 4 and 16."
    assert errors[1] > errors[2] > errors[4], "More room should give a smaller error."
    first, last = errors[1] - errors[4], errors[4] - errors[16]
    assert first > last, "The gain should get smaller and smaller."
    sizes = sorted(errors)
    chart = line_plot(
        {"unseen shapes": (sizes, [errors[s] for s in sizes])},
        "More room helps less and less", "numbers in the latent", "error",
    )
    show(chart, "latent_size", "The error falls quickly at first, and then hardly at all")


# %% [markdown]
# ## ch06.e4 (core): scale and go back
#
# You get tokens with the shape (shapes, places, channels). Return the scaled tokens, and a function that brings them back.
#
# <details><summary>Hint</summary>
#
# Use mean and spread of each channel over the first two directions: `tokens.mean((0, 1))` and `tokens.std((0, 1))`.
#
# </details>


# %%
def e4(tokens: torch.Tensor) -> tuple:
    """Scaled tokens, and a function that undoes the scaling."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Every channel gets spread 1, and nothing is lost."""
    torch.manual_seed(0)
    tokens = torch.randn(100, 64, 3) * torch.tensor([5.0, 1.0, 0.1]) + torch.tensor([9.0, 0, -1])
    scaled, undo = answer(tokens)
    assert torch.allclose(scaled.std((0, 1)), torch.ones(3), atol=1e-3), "The spread is not 1."
    assert scaled.mean((0, 1)).abs().max() < 1e-3, "The mean is not 0."
    assert torch.allclose(undo(scaled), tokens, atol=1e-4), "Going back does not work yet."


# %% [markdown]
# ## ch06.e5 (stretch): walk from one shape to another
#
# Take two codes `a` and `b`. Return `steps` codes on the straight line between them, with both ends included. If you decode them, one shape slowly turns into the other. Try it with the model of the lesson!
#
# <details><summary>Hint</summary>
#
# `torch.linspace(0, 1, steps)` gives the shares of b. Mix like in chapter 04: (1 − share) · a + share · b.
#
# </details>


# %%
def e5(a: torch.Tensor, b: torch.Tensor, steps: int) -> torch.Tensor:
    """Codes from a to b, shape (steps, *a.shape)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Both ends, and the middle."""
    torch.manual_seed(0)
    a, b = torch.randn(64, 8), torch.randn(64, 8)
    walk = answer(a, b, 5)
    assert walk.shape == (5, 64, 8), "Return one code for each step."
    assert torch.allclose(walk[0], a) and torch.allclose(walk[-1], b), "Include both ends."
    assert torch.allclose(walk[2], (a + b) / 2, atol=1e-6), "The middle is the average."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch06.e1": lambda: check_e1(e1),
            "ch06.e2": lambda: check_e2(e2),
            "ch06.e3": lambda: check_e3(e3),
            "ch06.e4": lambda: check_e4(e4),
            "ch06.e5": lambda: check_e5(e5),
        }
    )
