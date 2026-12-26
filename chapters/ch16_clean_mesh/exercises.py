# %% [markdown]
# # Exercises: a clean mesh
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import json

import numpy as np

from flow3d.core.conventions import l_shape_mesh
from flow3d.core.exercises import check_all
from flow3d.geometry.export_glb import corner_normals, glb

# %% [markdown]
# ## ch16.e1 (warm-up): the price of a collapse
#
# The corner of a box lies at (0, 0, 0). Its three planes are x = 0, y = 0 and z = 0. Each plane counts once. What does it cost to move the corner to (0.2, 0.1, 0)?
#
# <details><summary>Hint</summary>
#
# Add up the squared distances to the three planes, as in "Work it out on paper".
#
# </details>


# %%
def e1() -> float:
    """The price of this move."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The distances are 0.2, 0.1 and 0."""
    ours = answer()
    assert abs(ours - 0.3) > 1e-9, "Square each distance before you add them up."
    assert abs(ours - 0.05) < 1e-9, "Three distances, squared and added."


# %% [markdown]
# ## ch16.e2 (warm-up): which number goes where?
#
# Our file has two pictures: "color" and "surface". Each picture has the channels "red", "green" and "blue", and is saved as "sRGB" or "linear". Where do roughness, metalness and the red part of the base color go?
#
# <details><summary>Hint</summary>
#
# Look at the three details in "Step 4: bake the materials".
#
# </details>


# %%
def e2() -> dict[str, tuple[str, str, str]]:
    """For "roughness", "metalness" and "red color": (picture, channel, "sRGB" or "linear")."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """The rules of the glTF standard."""
    ours = answer()
    assert ours["roughness"] == ("surface", "green", "linear"), "Look at the roughness again."
    assert ours["metalness"] == ("surface", "blue", "linear"), "Look at the metalness again."
    assert ours["red color"] == ("color", "red", "sRGB"), "Colors are saved for eyes and screens."


# %% [markdown]
# ## ch16.e3 (core): choose the number of triangles for a game
#
# A game shows many chairs. Each one is at most `pixels` pixels tall on the screen. Together, the chairs may have `budget` triangles, and there are `chairs` of them.
#
# You get the worst gap for several numbers of triangles, in percent of the longest side. Nobody sees a gap below one pixel. Return the *smallest* number of triangles that keeps the worst gap below one pixel. If it breaks the budget, return the largest number that fits into the budget instead. If nothing fits, return None.
#
# <details><summary>Hint</summary>
#
# One pixel is 100 / `pixels` percent of a chair. First make a list of all numbers that fit into the budget.
#
# </details>


# %%
def e3(worst_gap: dict[int, float], pixels: int, chairs: int, budget: int) -> int | None:
    """The number of triangles for each chair."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Close and far chairs, rich and poor games."""
    gaps = {4000: 0.06, 1000: 0.31, 300: 0.81, 60: 9.3}
    assert answer(gaps, 100, 10, 100_000) == 300, "0.81% is less than one of 100 pixels."
    assert answer(gaps, 500, 10, 100_000) == 4000, "One of 500 pixels is 0.2%."
    assert answer(gaps, 500, 100, 100_000) == 1000, "Only 1,000 triangles fit into this budget."
    assert answer(gaps, 100, 1000, 10_000) is None, "Not even 60 triangles fit here."


# %% [markdown]
# ## ch16.e4 (core): where is the mesh open?
#
# In a closed mesh, every edge appears twice: once in each direction. Return the edges that have no partner, as a set of pairs (from, to).
#
# <details><summary>Hint</summary>
#
# A triangle (a, b, c) has the edges (a, b), (b, c) and (c, a). Put all of them into a set. Then look for the turned pair (b, a).
#
# </details>


# %%
def e4(faces: np.ndarray) -> set[tuple[int, int]]:
    """All edges without a partner."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """The "L" shape, whole and with one missing triangle."""
    faces = l_shape_mesh().faces
    assert answer(faces) == set(), "This mesh is closed."
    a, b, c = faces[0].tolist()
    lonely = {(b, a), (c, b), (a, c)}
    assert answer(faces[1:]) == lonely, "One missing triangle leaves three edges alone."


# %% [markdown]
# ## ch16.e5 (stretch): read the text block of a GLB file
#
# You get the content of a `.glb` file. Return its text block as a dictionary. The file starts with 12 bytes: the word `glTF`, a version and a length. Then comes the first block: 4 bytes with its length, 4 bytes with its name, and the text.
#
# <details><summary>Hint</summary>
#
# `int.from_bytes(content[12:16], "little")` is the length of the text. Then use `json.loads`.
#
# </details>


# %%
def e5(content: bytes) -> dict:
    """The text block of the file."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Write a small file, and read its text."""
    mesh = l_shape_mesh()
    text = answer(glb(mesh, corner_normals(mesh)))
    assert text["asset"]["version"] == "2.0"
    assert text["asset"]["extras"]["generated"] is True, "Our label must be in the file."
    assert text["accessors"][-1]["count"] == 3 * len(mesh.faces)
    assert json.dumps(text), "The answer must be a plain dictionary."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
