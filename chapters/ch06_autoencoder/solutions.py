# %% [markdown]
# # Worked solutions: your first 3D autoencoder
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5, train_tiny

# %% [markdown]
# ## ch06.e1: squeeze and rebuild by hand
#
# The code is 12 / 9 = 1.33. The rebuilt row is (2.67, 1.33, 2.67). The input (4, 2, 1) does not follow the pattern, so the error is large.


# %%
def e1() -> tuple[float, list[float]]:
    """The code, and the rebuilt row."""
    return 12 / 9, [24 / 9, 12 / 9, 24 / 9]


# %% [markdown]
# ## ch06.e2: how strong is the squeeze?
#
# Large models squeeze more strongly, because finer grids hold more boring numbers.


# %%
def e2(n: int, tokens: int, channels: int) -> float:
    """Numbers before, divided by numbers after."""
    return n**3 / (tokens * channels)


# %% [markdown]
# ## ch06.e3: the size of the latent
#
# The curve falls quickly and then becomes flat. A good size for a generator is near the bend: more numbers hardly help the shape, but each one must be generated.


# %%
def e3() -> dict[int, float]:
    """The error on unseen shapes for the latent sizes 1, 2, 4 and 16."""
    return {size: train_tiny(size) for size in (1, 2, 4, 16)}


# %% [markdown]
# ## ch06.e4: scale and go back
#
# The function remembers mean and spread. In a real project, they belong into the checkpoint.


# %%
def e4(tokens: torch.Tensor) -> tuple:
    """Scaled tokens, and a function that undoes the scaling."""
    mean, spread = tokens.mean((0, 1)), tokens.std((0, 1))
    return (tokens - mean) / spread, lambda scaled: scaled * spread + mean


# %% [markdown]
# ## ch06.e5: walk from one shape to another
#
# In a tidy latent space, the shapes on the way look sensible too. Without the pull towards the bell curve, some of them may break.


# %%
def e5(a: torch.Tensor, b: torch.Tensor, steps: int) -> torch.Tensor:
    """Codes from a to b, shape (steps, *a.shape)."""
    share = torch.linspace(0, 1, steps).view(-1, *[1] * a.ndim)
    return (1 - share) * a + share * b


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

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
