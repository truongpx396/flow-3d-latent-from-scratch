# %% [markdown]
# # Worked solutions: color, roughness and metal
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.conventions import linear_to_srgb, srgb_to_linear
from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch15.e1: what do we see?
#
# 0.71 of the light arrives. So we see 0.71 · (0.80, 0.40, 0.20) = (0.57, 0.28, 0.14).


# %%
def e1() -> tuple[float, float, float]:
    """The red, green and blue light that we see, rounded to two digits."""
    return 0.57, 0.28, 0.14


# %% [markdown]
# ## ch15.e2: describe real things
#
# The wet stone is the interesting one. Water makes a smooth layer, so the roughness falls. It also makes the color darker, but it does not turn stone into metal.


# %%
def e2() -> dict[str, tuple[str, int]]:
    """For each thing: ("low" or "high", 0 or 1)."""
    return {"chrome tap": ("low", 1), "chalk": ("high", 0), "wet stone": ("low", 0)}


# %% [markdown]
# ## ch15.e3: a smaller picture
#
# The right answer for black and white dots is 0.74, not 0.5. With the wrong average, small versions of textures get darker and darker. Many programs had this mistake for years.


# %%
def e3(picture: torch.Tensor) -> torch.Tensor:
    """The picture with half the height and half the width."""
    height, width, _ = picture.shape
    light = srgb_to_linear(picture)
    small = light.reshape(height // 2, 2, width // 2, 2, 3).mean(dim=(1, 3))
    return linear_to_srgb(small)


# %% [markdown]
# ## ch15.e4: spot the baked-in light
#
# This test can be wrong. A chair with a light seat and dark legs also has brighter points that look up. So use it as a warning, and then look at the object in another light.


# %%
def e4(colors: torch.Tensor, normals: torch.Tensor) -> bool:
    """True if the light seems to be baked into the color."""
    bright = colors.mean(dim=1)
    around = (bright - bright.mean()).square().sum()
    if around < 1e-6 * len(bright):
        return False
    x = torch.cat([torch.ones(len(normals), 1), normals], dim=1)
    guess = x @ torch.linalg.lstsq(x, bright[:, None]).solution
    left = (bright - guess[:, 0]).square().sum()
    return bool(1 - left / around > 0.3)


# %% [markdown]
# ## ch15.e5: take the light out
#
# Here the soft light saves us: it reaches every point, so we never divide by 0. With real photos, nobody tells us the light, and there are shadows and shine. That is why a model has to learn what is likely.


# %%
def e5(photo, normals, to_lamp, lamp, soft) -> torch.Tensor:
    """The linear color of the material, (count, 3)."""
    share = (normals @ to_lamp).clamp(min=0)[:, None]
    return photo / (lamp * share + soft)


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch15.e1": lambda: check_e1(e1),
            "ch15.e2": lambda: check_e2(e2),
            "ch15.e3": lambda: check_e3(e3),
            "ch15.e4": lambda: check_e4(e4),
            "ch15.e5": lambda: check_e5(e5),
        }
    )
