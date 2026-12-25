# %% [markdown]
# # Worked solutions: your first 3D latent generator
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import numpy as np
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap_matrix
from flow3d.core.stages import Latent

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch07.e1: one step on paper
#
# The mixed point is (0.75 · 0 + 0.25 · 4, 0.75 · 2 − 0.25 · 2) = (1, 1). The velocity is (4 − 0, −2 − 2) = (4, −4). After the step we are at (1 + 3, 1 − 3) = (4, −2).


# %%
def e1() -> tuple[list[float], list[float], list[float]]:
    """Mixed point, velocity, end point."""
    return [1, 1], [4, -4], [4, -2]


# %% [markdown]
# ## ch07.e2: the recipe
#
# The flow model works with scaled latents, and the decoder does not. So the scale changes between them.


# %%
def e2() -> list[str]:
    """Five steps in order."""
    return ["noise", "flow model", "scale back", "decode", "marching cubes"]


# %% [markdown]
# ## ch07.e3: the wrong scale
#
# Your friend added the mean first and multiplied afterwards. We must undo the steps in reverse order: first multiply, then add. No error message tells you about this mistake. You only see bad shapes.


# %%
def e3(model, scaled: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """The repaired version."""
    return model.decode(Latent(scaled * std + mean)).values


# %% [markdown]
# ## ch07.e4: is it copying?
#
# The limit of 0.05 is a choice. With many samples, you can use a smaller one.


# %%
def e4(new: torch.Tensor, test: torch.Tensor, train: torch.Tensor) -> bool:
    """True when the model copies its training shapes."""
    near_new = overlap_matrix(new, train).max(dim=1).values.mean()
    near_test = overlap_matrix(test, train).max(dim=1).values.mean()
    return bool(near_new > near_test + 0.05)


# %% [markdown]
# ## ch07.e5: remove the crumbs
#
# Be careful with objects that really have several parts, such as a pair of shoes. This function would throw one shoe away.


# %%
def e5(grid: torch.Tensor) -> torch.Tensor:
    """Only the largest piece."""
    from skimage.measure import label

    number = label((grid < 0).numpy(), connectivity=1)
    sizes = np.bincount(number.ravel())
    sizes[0] = 0  # the outside does not count
    crumbs = torch.from_numpy((number > 0) & (number != sizes.argmax()))
    return torch.where(crumbs, torch.full_like(grid, 1e-3), grid)


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch07.e1": lambda: check_e1(e1),
            "ch07.e2": lambda: check_e2(e2),
            "ch07.e3": lambda: check_e3(e3),
            "ch07.e4": lambda: check_e4(e4),
            "ch07.e5": lambda: check_e5(e5),
        }
    )
