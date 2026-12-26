# %% [markdown]
# # Worked solutions: from latent to Gaussian splats
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import math

import torch

from flow3d.core.exercises import check_all
from flow3d.models.splats.render import Splats, render_splats

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch17.e1: three splats in one pixel
#
# The first takes 0.5 and lets 0.5 pass. The second takes 0.8 of that, which is 0.4, and lets 0.1 pass. The third takes all of it. Nothing is left for the background.


# %%
def e1() -> tuple[float, float, float, float]:
    """The shares of the first, second and third splat, and of the background."""
    return 0.5, 0.4, 0.1, 0.0


# %% [markdown]
# ## ch17.e2: mesh or splats?
#
# The fern is the only job where the object just has to look right.


# %%
def e2() -> dict[str, str]:
    """For each job: "mesh" or "splats"."""
    return {"print": "mesh", "fern": "splats", "lamp": "mesh", "car": "mesh"}


# %% [markdown]
# ## ch17.e3: look from below
#
# A mistake that no training picture shows stays hidden, until somebody looks there. So always check from below, too.


# %%
def e3(splats: Splats, truth: Splats, heights: list[float]) -> float:
    """The height of the camera at which the mistake is easiest to see."""

    def wrong(height: float) -> float:
        """The average difference between both pictures."""
        a, b = (render_splats(s, 35.0, height, 96) for s in (splats, truth))
        return (a - b).abs().mean().item()

    return max(heights, key=wrong)


# %% [markdown]
# ## ch17.e4: turn an object
#
# If you forget the rotation, round splats still look right. Long ones point in the wrong direction.


# %%
def e4(splats: Splats, angle: float) -> Splats:
    """The same object, turned around the y axis."""
    a = math.radians(angle)
    x, y, z = splats.center.unbind(-1)
    center = torch.stack([x * math.cos(a) + z * math.sin(a), y,
                          z * math.cos(a) - x * math.sin(a)], dim=-1)  # fmt: skip
    c, s = math.cos(a / 2), math.sin(a / 2)
    w, i, j, k = splats.rotation.unbind(-1)
    rotation = torch.stack([c * w - s * j, c * i + s * k, c * j + s * w, c * k - s * i], dim=-1)
    return Splats(center, splats.scale, rotation, splats.opacity, splats.color)


# %% [markdown]
# ## ch17.e5: half the file
#
# This score knows nothing about splats that hide inside the object. A better one adds up the shares that each splat gets in many pictures.


# %%
def e5(splats: Splats, share: float) -> Splats:
    """The most important splats."""
    longest = splats.scale.sort(dim=-1, descending=True).values
    score = splats.opacity * longest[:, 0] * longest[:, 1]
    return splats[score.argsort(descending=True)[: int(share * len(splats))]]


# %% [markdown]
# ## Check them all

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch17.e1": lambda: check_e1(e1),
            "ch17.e2": lambda: check_e2(e2),
            "ch17.e3": lambda: check_e3(e3),
            "ch17.e4": lambda: check_e4(e4),
            "ch17.e5": lambda: check_e5(e5),
        }
    )
