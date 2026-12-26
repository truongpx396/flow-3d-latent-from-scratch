# %% [markdown]
# # Worked solutions: a clean mesh
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import json

import numpy as np

from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch16.e1: the price of a collapse
#
# 0.2² + 0.1² + 0² = 0.04 + 0.01 = 0.05.


# %%
def e1() -> float:
    """The price of this move."""
    return 0.2**2 + 0.1**2


# %% [markdown]
# ## ch16.e2: which number goes where?
#
# The red channel of the second picture stays empty. Some files use it for the shade in corners.


# %%
def e2() -> dict[str, tuple[str, str, str]]:
    """For "roughness", "metalness" and "red color": (picture, channel, "sRGB" or "linear")."""
    return {
        "roughness": ("surface", "green", "linear"),
        "metalness": ("surface", "blue", "linear"),
        "red color": ("color", "red", "sRGB"),
    }


# %% [markdown]
# ## ch16.e3: choose the number of triangles for a game
#
# Real games go one step further. They keep several versions of each object, and show the small ones far away.


# %%
def e3(worst_gap: dict[int, float], pixels: int, chairs: int, budget: int) -> int | None:
    """The number of triangles for each chair."""
    fits = [n for n in worst_gap if n * chairs <= budget]
    good = [n for n in fits if worst_gap[n] < 100 / pixels]
    return min(good) if good else max(fits, default=None)


# %% [markdown]
# ## ch16.e4: where is the mesh open?
#
# These edges are the rim of the hole, walked in the wrong direction. That is how `fill_holes` finds its way.


# %%
def e4(faces: np.ndarray) -> set[tuple[int, int]]:
    """All edges without a partner."""
    edges = {(u, v) for a, b, c in faces.tolist() for u, v in ((a, b), (b, c), (c, a))}
    return {(u, v) for u, v in edges if (v, u) not in edges}


# %% [markdown]
# ## ch16.e5: read the text block of a GLB file
#
# With these few lines you can look into any `.glb` file from the internet.


# %%
def e5(content: bytes) -> dict:
    """The text block of the file."""
    length = int.from_bytes(content[12:16], "little")
    return json.loads(content[20 : 20 + length])


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch16.e1": lambda: check_e1(e1),
            "ch16.e2": lambda: check_e2(e2),
            "ch16.e3": lambda: check_e3(e3),
            "ch16.e4": lambda: check_e4(e4),
            "ch16.e5": lambda: check_e5(e5),
        }
    )
