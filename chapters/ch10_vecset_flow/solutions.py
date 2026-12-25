# %% [markdown]
# # Worked solutions: new shapes from sets of vectors
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.models.vecset_flow import vectors_now

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch10.e1: one step by hand
#
# The arrows are 4, 1 and −5. Half of them brings the tokens to 2, 3.5 and 6.5. The average is still 4.


# %%
def e1() -> list[float]:
    """The three tokens after the step, in the same order."""
    return [0 + 0.5 * 4, 3 + 0.5 * 1, 9 - 0.5 * 5]


# %% [markdown]
# ## ch10.e2: the work of a growing set
#
# About a third of the comparisons is left, and nearly all of it belongs to the last quarter of the steps.


# %%
def e2() -> float:
    """The share of the work that is left, between 0 and 1."""
    return 0.5 / 16 + 0.25 / 4 + 0.25


# %% [markdown]
# ## ch10.e3: fixed against growing at the same cost
#
# The growing training of the lesson costs as much as 500 steps with 64 vectors. When you try it, the short fixed training usually makes more broken shapes.


# %%
def e3(few: int, many: int, steps: int) -> int:
    """Steps with all vectors that cost as much as the growing training."""
    return sum(vectors_now(step / steps, few, many) for step in range(steps)) // many


# %% [markdown]
# ## ch10.e4: who peeks at the order?
#
# Smoothing over neighbors is easy to miss, because it has no positions. But "the neighbor in the list" is a kind of order, too. All convolutions share this habit.


# %%
def e4(networks: dict) -> set[str]:
    """Names of the networks that use the order of the tokens."""
    x, order = torch.randn(2, 6, 4), torch.tensor([4, 2, 0, 5, 1, 3])
    return {
        name
        for name, net in networks.items()
        if not torch.allclose(net(x)[:, order], net(x[:, order]), atol=1e-4)
    }


# %% [markdown]
# ## ch10.e5: the average of a set with padding
#
# This only works because the padding is a normal number. If it could be `nan`, zero times `nan` would still be `nan`. Then `torch.where(real[..., None], tokens, 0)` is safer.


# %%
def e5(tokens: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Average of the real tokens: (batch, count, channels) to (batch, channels)."""
    total = (tokens * real[..., None]).sum(dim=1)
    return total / real.sum(dim=1, keepdim=True).clamp(min=1)


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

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
