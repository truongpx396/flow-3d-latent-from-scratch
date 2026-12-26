# %% [markdown]
# # Exercises: from latent to Gaussian splats
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import math

import torch

from flow3d.core.conventions import boxes_mesh
from flow3d.core.device import seeded
from flow3d.core.exercises import check_all
from flow3d.core.surface import mesh_points
from flow3d.models.splats.render import Splats, render_splats

# %% [markdown]
# ## ch17.e1 (warm-up): three splats in one pixel
#
# Three splats cover one pixel. From front to back, their opacities are 0.5, 0.8 and 1.0. How much does each of them count? And how much of the white background is left?
#
# <details><summary>Hint</summary>
#
# As in "Work it out on paper". Always multiply the opacity by what the splats in front let pass.
#
# </details>


# %%
def e1() -> tuple[float, float, float, float]:
    """The shares of the first, second and third splat, and of the background."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The four shares must add up to 1."""
    ours = answer()
    assert abs(sum(ours) - 1) < 1e-6, "Together, all shares make exactly 1."
    left = 1.0
    for share, opacity in zip(ours, (0.5, 0.8, 1.0, 1.0), strict=True):
        assert abs(share - left * opacity) < 1e-6, "What do the splats in front let pass?"
        left -= left * opacity


# %% [markdown]
# ## ch17.e2 (warm-up): mesh or splats?
#
# Choose "mesh" or "splats" for each job:
#
# - "print": a small figure for a 3D printer
# - "fern": a fern with thousands of thin leaves, to be turned around on a web page
# - "lamp": a lamp in an app where the user moves the sun
# - "car": a car whose doors must open in a film
#
# <details><summary>Hint</summary>
#
# Splats are good when an object only has to look right. Does the job need a surface, new light or moving parts?
#
# </details>


# %%
def e2() -> dict[str, str]:
    """For each job: "mesh" or "splats"."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Three jobs need a real surface."""
    ours = answer()
    assert ours["print"] == "mesh", "A printer needs a closed surface."
    assert ours["fern"] == "splats", "Thin leaves are hard for a mesh, and nothing has to change."
    assert ours["lamp"] == "mesh", "The light changes. Splats keep the old one."
    assert ours["car"] == "mesh", "Doors that open need parts with clean surfaces."


# %% [markdown]
# ## ch17.e3 (core): look from below
#
# A splat decoder was trained with pictures from above only. You get its splats and the true ones. Draw both from the heights in `heights` (the tilt of the camera in degrees, below 0 means from below). Return the height at which they differ most.
#
# Then look at the object yourself: `on_white(render_splats(splats, 35, height, 256))` gives you a picture.
#
# <details><summary>Hint</summary>
#
# One loop is enough. The difference is the average of `(a - b).abs()`. Turn the camera to 35 degrees each time.
#
# </details>


# %%
def e3(splats: Splats, truth: Splats, heights: list[float]) -> float:
    """The height of the camera at which the mistake is easiest to see."""
    raise NotImplementedError


def toy_table() -> tuple[Splats, torch.Tensor]:
    """A table made of 3,000 small discs, and the direction in which each one looks."""
    boxes = [[[-0.5, 0.2, -0.4], [0.5, 0.3, 0.4]]]
    for x, z in ((-0.5, -0.4), (0.4, -0.4), (-0.5, 0.3), (0.4, 0.3)):
        boxes.append([[x, -0.5, z], [x + 0.1, 0.2, z + 0.1]])
    points, normals = mesh_points(boxes_mesh(torch.tensor(boxes).numpy()), 3000, seeded(0))
    bright = (0.4 + 0.5 * normals[:, 1:2].clamp(min=0)).expand(-1, 3)
    count = len(points)
    turned = torch.tensor([1.0, 0, 0, 0]).repeat(count, 1)
    splats = Splats(points.float(), torch.full((count, 3), 0.015), turned,
                    torch.full((count,), 0.95), bright * torch.tensor([0.9, 0.6, 0.3]))  # fmt: skip
    return splats, normals


def check_e3(answer) -> None:
    """The splats of all surfaces that look down are missing."""
    truth, normals = toy_table()
    heights = [-60.0, -30.0, 0.0, 30.0, 60.0]
    assert answer(truth[normals[:, 1] > -0.5], truth, heights) == -60.0, "The bottom is missing."
    assert answer(truth[normals[:, 1] < 0.5], truth, heights) == 60.0, "Now the top is missing."


# %% [markdown]
# ## ch17.e4 (core): turn an object
#
# Turn all splats of an object around the y axis. The angle is given in degrees. An object that looked toward +Z looks toward +X after 90 degrees.
#
# Two things must turn: the centers and the rotation of each splat. The size, the opacity and the color stay.
#
# <details><summary>Hint</summary>
#
# The center (x, y, z) goes to (x · cos + z · sin, y, z · cos − x · sin). As four numbers, the turn is p = (cos(angle / 2), 0, sin(angle / 2), 0). First comes the old rotation, then the new one: the product p · q. For this p it is (c·w − s·y, c·x + s·z, c·y + s·w, c·z − s·x).
#
# </details>


# %%
def e4(splats: Splats, angle: float) -> Splats:
    """The same object, turned around the y axis."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Turn the object, and walk around it by the same angle: the picture must stay."""
    random = seeded(3)
    long = torch.rand(200, 3, generator=random) * 0.06 + 0.005
    splats = Splats(torch.rand(200, 3, generator=random) * 0.8 - 0.4, long,
                    torch.randn(200, 4, generator=random), torch.rand(200, generator=random),
                    torch.rand(200, 3, generator=random))  # fmt: skip
    for angle in (90.0, -35.0):
        turned = answer(splats, angle)
        front = Splats(torch.tensor([[0.0, 0.0, 0.4]]), *(getattr(splats, n)[:1] for n in
                       ("scale", "rotation", "opacity", "color")))  # fmt: skip
        a = math.radians(angle)
        place = torch.tensor([[0.4 * math.sin(a), 0.0, 0.4 * math.cos(a)]])
        assert torch.allclose(answer(front, angle).center, place, atol=1e-5), "Check the centers."
        gap = (render_splats(turned, 20 + angle, 25, 96) - render_splats(splats, 20, 25, 96)).abs()
        assert gap.max() < 0.02, "The centers are right. Do the splats themselves turn, too?"


# %% [markdown]
# ## ch17.e5 (stretch): half the file
#
# Many splats hardly show in any picture. Keep only a part of them, and let the pictures change as little as possible. `share` is the part to keep, such as 0.5.
#
# <details><summary>Hint</summary>
#
# Give each splat a score. Large and solid splats matter most: the opacity times the product of its two longest sides. `argsort` finds the best ones.
#
# </details>


# %%
def e5(splats: Splats, share: float) -> Splats:
    """The most important splats."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Compare with a random choice of the same size, from four sides."""
    table, _ = toy_table()
    random = seeded(5)
    faint = Splats(table.center + 0.05 * torch.randn(3000, 3, generator=random),
                   table.scale * 0.5, table.rotation,
                   0.15 * torch.rand(3000, generator=random), table.color)  # fmt: skip
    whole = Splats(*(torch.cat([getattr(table, n), getattr(faint, n)]) for n in
                     table.__annotations__))  # fmt: skip
    whole = whole[torch.randperm(6000, generator=random)]

    def change(some: Splats) -> float:
        """How much the pictures change."""
        return sum((render_splats(some, t, 25, 96) - render_splats(whole, t, 25, 96)).abs().mean()
                   for t in (0, 90, 180, 270)).item()  # fmt: skip

    ours = answer(whole, 0.5)
    assert len(ours) <= 3000, "Keep only half of them."
    assert change(ours) < 0.3 * change(whole[:3000]), "A random choice is almost as good."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
