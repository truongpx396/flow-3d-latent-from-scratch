# %% [markdown]
# # Exercises: color, roughness and metal
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import math

import torch
import torch.nn.functional as F

from flow3d.core.conventions import linear_to_srgb
from flow3d.core.exercises import check_all
from flow3d.core.pictures import view_axes

# %% [markdown]
# ## ch15.e1 (warm-up): what do we see?
#
# A matte wall has the linear color (0.80, 0.40, 0.20). A white lamp with the strength 1 shines on it. The light comes in at an angle of 45 degrees. Which linear color do we see?
#
# <details><summary>Hint</summary>
#
# As in "Work it out on paper". The cosine of 45 degrees is about 0.71.
#
# </details>


# %%
def e1() -> tuple[float, float, float]:
    """The red, green and blue light that we see, rounded to two digits."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Multiply by the share that arrives."""
    share = math.cos(math.radians(45))
    for ours, color in zip(answer(), (0.80, 0.40, 0.20), strict=True):
        assert abs(ours - color * share) < 0.011, "Every number gets the same factor."


# %% [markdown]
# ## ch15.e2 (warm-up): describe real things
#
# Choose the roughness ("low" or "high") and the metalness (0 or 1) for these three things:
#
# - "chrome tap": a clean tap in a bathroom
# - "chalk": a piece of chalk
# - "wet stone": a dark stone with a thin layer of water
#
# <details><summary>Hint</summary>
#
# Do you see a small, sharp shine? And is the thing made of metal? Water is no metal.
#
# </details>


# %%
def e2() -> dict[str, tuple[str, int]]:
    """For each thing: ("low" or "high", 0 or 1)."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Shine first, then the metal."""
    ours = answer()
    assert ours["chrome tap"] == ("low", 1), "Chrome is a metal, and it works like a mirror."
    assert ours["chalk"] == ("high", 0), "Chalk has no shine at all."
    assert ours["wet stone"] == ("low", 0), "The water makes it shiny, but not to metal."


# %% [markdown]
# ## ch15.e3 (core): a smaller picture
#
# Make a picture half as large. Each new pixel is the average of 2 × 2 old ones. The picture holds sRGB numbers from 0 to 1, (height, width, 3), and the result must be sRGB too.
#
# Be careful: the average of two lights is only right for linear numbers.
#
# <details><summary>Hint</summary>
#
# `flow3d.core.conventions` has `srgb_to_linear` and `linear_to_srgb`. For the average, `view(h // 2, 2, w // 2, 2, 3)` helps.
#
# </details>


# %%
def e3(picture: torch.Tensor) -> torch.Tensor:
    """The picture with half the height and half the width."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Black and white dots must look like a light grey from far away."""
    dots = torch.zeros(4, 6, 3)
    dots[::2, ::2] = dots[1::2, 1::2] = 1.0
    small = answer(dots)
    assert small.shape == (2, 3, 3), "The picture must be half as large."
    assert not torch.allclose(small, torch.tensor(0.5)), "This is the average of sRGB numbers."
    assert torch.allclose(small, linear_to_srgb(torch.tensor(0.5)), atol=1e-3)
    flat = torch.rand(1, 1, 3).expand(4, 4, 3)
    assert torch.allclose(answer(flat), flat[:2, :2], atol=1e-3), "An even color must stay."


# %% [markdown]
# ## ch15.e4 (core): spot the baked-in light
#
# You get the colors of many surface points, (count, 3), and the directions in which the surface looks there, (count, 3). Is there light in the color?
#
# Here is a good sign. With baked-in light, the points that look toward the lamp are brighter. So the brightness can be guessed from the direction. With a clean material it cannot.
#
# Fit `brightness = a + b · direction`, and calculate how much of the differences this explains. Return True when it is more than 30%.
#
# <details><summary>Hint</summary>
#
# The brightness is the average of the three colors. `torch.linalg.lstsq(x, y).solution` does the fit, where `x` has the columns 1, nx, ny, nz. The explained share is 1 − (squares that are left) / (squares around the average). An even color has no differences at all: that is clean.
#
# </details>


# %%
def e4(colors: torch.Tensor, normals: torch.Tensor) -> bool:
    """True if the light seems to be baked into the color."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Even and striped balls, clean and with baked-in light from several sides."""
    random = torch.Generator().manual_seed(0)
    normals = F.normalize(torch.randn(4000, 3, generator=random), dim=-1)
    even = torch.tensor([0.5, 0.3, 0.2]).expand(4000, 3)
    stripes = torch.where((normals[:, :1] * 25).sin() > 0, 0.6, 0.35).expand(4000, 3)
    assert not answer(even, normals), "An even color is clean."
    assert not answer(stripes, normals), "Stripes are a pattern, not light."
    for turn, tilt in ((30, 60), (-70, 15), (150, 40)):
        arrives = (normals @ view_axes(turn, tilt)[2]).clamp(min=0)[:, None] + 0.3
        assert answer(even * arrives, normals), "This ball has a bright side and a dark side."
        assert answer(stripes * arrives, normals), "Light on top of a pattern is light too."


# %% [markdown]
# ## ch15.e5 (stretch): take the light out
#
# When you know the light and the shape, you can go backwards. You get the linear colors in a photo of a matte object, (count, 3), and the directions of its surface. You also know the direction to the lamp, the color of the lamp and the soft light from everywhere. Calculate the material.
#
# <details><summary>Hint</summary>
#
# Write down the way forward first: photo = color · (lamp · share + soft). The share is the cosine, and never below 0. Then solve it for the color.
#
# </details>


# %%
def e5(photo, normals, to_lamp, lamp, soft) -> torch.Tensor:
    """The linear color of the material, (count, 3)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Forward, then back. Also on the dark side."""
    random = torch.Generator().manual_seed(1)
    color = torch.rand(500, 3, generator=random)
    normals = F.normalize(torch.randn(500, 3, generator=random), dim=-1)
    to_lamp = view_axes(-70, 15)[2]
    lamp, soft = torch.tensor([1.2, 0.7, 0.35]), torch.tensor([0.12, 0.14, 0.22])
    share = (normals @ to_lamp).clamp(min=0)[:, None]
    ours = answer(color * (lamp * share + soft), normals, to_lamp, lamp, soft)
    assert ours.isfinite().all(), "Some points lie in the shade. Do not divide by 0."
    assert torch.allclose(ours, color, atol=1e-4)


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
