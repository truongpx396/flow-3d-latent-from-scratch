# %% [markdown]
# # Worked solutions: tensors and the training loop
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch01.e1: one step on paper
#
# The guess is 2 · 3 = 6, so the loss is (6 − 12)² = 36. The slope is 2 · (−6) · 3 = −36. The new weight is 2 + 0.05 · 36 = 3.8. The new guess is 11.4, and the new loss is 0.36.


# %%
def e1() -> tuple[float, float, float, float]:
    """Loss, slope, new weight, new loss."""
    return 36, -36, 3.8, 0.36


# %% [markdown]
# ## ch01.e2: predict the shapes
#
# In `a - b`, the shape of `b` lines up with the last direction of `a`, so nothing changes. The other four lose or join directions.


# %%
def e2() -> list[tuple]:
    """Five shapes."""
    return [(4, 100, 3), (4, 100), (3,), (4, 3), (4, 300)]


# %% [markdown]
# ## ch01.e3: what is wrong with this learning rate?
#
# The limit of 1% is a choice, not a law. For a real network you would compare with an earlier run.


# %%
def e3(losses: list[float]) -> str:
    """Judge a learning rate from its losses."""
    if losses[-1] > losses[0]:
        return "too large"
    return "too small" if losses[-1] > 0.01 * losses[0] else "good"


# %% [markdown]
# ## ch01.e4: repair this loop
#
# The old loop cleared the slopes before it used them, so nothing moved. And (32, 1) minus (32,) gives (32, 32): every guess was compared with every target. Taking column 0 of the guesses makes both shapes equal.


# %%
def e4(model: nn.Module, batches: list, lr: float) -> None:
    """Train `model` on a list of (x, y) pairs."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for x, y in batches:
        loss = ((model(x)[:, 0] - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


# %% [markdown]
# ## ch01.e5: slopes without backward
#
# This needs two calls per entry. A million weights would need two million calls for one step. Automatic differentiation needs about the work of three calls, for any number of weights.


# %%
def e5(function, x: torch.Tensor, tiny: float = 1e-5) -> torch.Tensor:
    """Slopes with the shape of `x`, found by pushing."""
    slopes = torch.zeros_like(x)
    for i in range(x.numel()):
        up, down = x.clone(), x.clone()
        up.view(-1)[i] += tiny
        down.view(-1)[i] -= tiny
        slopes.view(-1)[i] = (function(up) - function(down)) / (2 * tiny)
    return slopes


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch01.e1": lambda: check_e1(e1),
            "ch01.e2": lambda: check_e2(e2),
            "ch01.e3": lambda: check_e3(e3),
            "ch01.e4": lambda: check_e4(e4),
            "ch01.e5": lambda: check_e5(e5),
        }
    )
