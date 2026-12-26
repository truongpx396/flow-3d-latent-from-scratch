# %% [markdown]
# # Exercises: fine shapes in few tokens
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.conventions import Mesh, cell_centers, l_shape_mesh
from flow3d.core.exercises import check_all
from flow3d.models.sparse.dual_grid import from_dual_grid, to_dual_grid

# %% [markdown]
# ## ch13.e1 (warm-up): squeeze a tiny brick
#
# A brick with 2 × 2 cells holds these distances:
#
# | | y = 0 | y = 1 |
# |---|---|---|
# | **x = 0** | 0 | 2 |
# | **x = 1** | −1 | 1 |
#
# Which three numbers does the encoder of the lesson keep: the average, the slope along x and the slope along y? And do all four distances come back?
#
# <details><summary>Hint</summary>
#
# The slope along x is the average of the lower row minus the average of the upper row.
#
# </details>


# %%
def e1() -> tuple[tuple[float, float, float], bool]:
    """The three numbers, and whether the brick comes back without an error."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compute it from the brick."""
    brick = torch.tensor([[0.0, 2.0], [-1.0, 1.0]])
    along_x = brick[1].mean() - brick[0].mean()
    along_y = brick[:, 1].mean() - brick[:, 0].mean()
    numbers, exact = answer()
    right = torch.stack([brick.mean(), along_x, along_y])
    assert torch.allclose(torch.tensor(numbers).float(), right), "Compute the averages again."
    side = torch.tensor([-0.5, 0.5])
    back = right[0] + right[1] * side[:, None] + right[2] * side
    assert exact is torch.equal(back, brick), "Send your three numbers through the decoder."


# %% [markdown]
# ## ch13.e2 (warm-up): which side is it?
#
# Five bricks lie in a row. Only the second and the fourth touch the surface, so only these two are kept. From left to right, their distances are:
#
# - second brick: 0.8, 0.2, −0.3, −0.9
# - fourth brick: −0.7, −0.1, 0.4, 1.0
#
# On which side are the first, the third and the fifth brick? Answer −1 for inside and 1 for outside.
#
# <details><summary>Hint</summary>
#
# Look at the number that lies next to the missing brick.
#
# </details>


# %%
def e2() -> tuple[int, int, int]:
    """The sides of the first, the third and the fifth brick."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """The numbers at the borders decide."""
    second, fourth = [0.8, 0.2, -0.3, -0.9], [-0.7, -0.1, 0.4, 1.0]
    signs = [1 if v > 0 else -1 for v in (second[0], second[-1], fourth[-1])]
    assert list(answer()) == signs, "Which number touches the missing brick?"


# %% [markdown]
# ## ch13.e3 (core): be generous with children
#
# A forgotten brick leaves a hole in the surface. A brick too many costs only a little time. So it can pay to keep children that the model is not sure about.
#
# Write a function that takes the scores of all children, (count, 8). A score is a logit: the probability is `sigmoid(score)`. Keep every child with a probability above `limit`. Every token also keeps its best child, even when that one is below the limit.
#
# <details><summary>Hint</summary>
#
# Make a first answer with the limit. Then use `argmax` to set one more child of each token to True.
#
# </details>


# %%
def e3(scores: torch.Tensor, limit: float) -> torch.Tensor:
    """Which children to keep: (count, 8), True or False."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Every token keeps at least one, and a lower limit keeps more."""
    scores = torch.randn(200, 8, generator=torch.Generator().manual_seed(0)) - 1.5
    before = scores.clone()
    for limit in (0.1, 0.5, 0.9):
        keep = answer(scores, limit)
        assert keep.dtype == torch.bool and keep.shape == scores.shape, "Return True and False."
        assert keep[scores.sigmoid() > limit].all(), "A likely child is missing."
        assert keep.any(dim=1).all(), "Every token must keep a child."
        extra = keep & (scores.sigmoid() <= limit)
        best = scores == scores.amax(dim=1, keepdim=True)
        assert not (extra & ~best).any(), "Below the limit, only the best child may stay."
    assert torch.equal(scores, before), "Do not change the scores."


# %% [markdown]
# ## ch13.e4 (core): how thin may a sheet be?
#
# A flat sheet lies level somewhere in the cube, at a random height. It has the thickness `t`, and the cube has the side 1 with `n` cells per side. A distance grid finds the sheet only when at least one row of cell centers lies inside it.
#
# How likely is that? Write a formula. Then use it to answer: how many cells per side does a sheet need that is 0.004 thick, such as a thin metal plate, so that it is never lost?
#
# <details><summary>Hint</summary>
#
# The rows of centers are 1/n apart. Compare this with the thickness. A chance is never larger than 1.
#
# </details>


# %%
def e4(t: float, n: int) -> float:
    """The chance that a flat sheet is found."""
    raise NotImplementedError


def e4_cells() -> int:
    """Cells per side for a sheet that is 0.004 thick."""
    raise NotImplementedError


def check_e4(answer, cells) -> None:
    """Try many heights."""
    for t, n in ((0.02, 16), (0.02, 32), (0.01, 64), (0.05, 64)):
        rows = cell_centers(n)[0, :, 0, 1]
        heights = torch.linspace(-0.4, 0.4, 20001)
        seen = ((heights[:, None] - rows).abs() < t / 2).any(dim=1).float().mean().item()
        given = answer(t, n)
        words = f"{t} thick, {n} cells: {seen:.0%}, and you say {given:.0%}."
        assert abs(given - seen) < 0.02, words
    assert cells() == 250, "The rows must be exactly as far apart as the sheet is thick."


# %% [markdown]
# ## ch13.e5 (stretch): count the holes
#
# A network that predicts a dual grid makes some flags wrong. Then squares are missing. To notice this, count the open edges of the mesh: edges that belong to only one triangle. A closed surface has none.
#
# <details><summary>Hint</summary>
#
# Each triangle has three edges. Sort the two numbers of each edge, so that both directions look the same. Then count how often each edge appears.
#
# </details>


# %%
def e5(mesh: Mesh) -> int:
    """How many edges belong to only one triangle."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """A closed shape, and the same shape with one forgotten flag."""
    grid = to_dual_grid(l_shape_mesh(), 16)
    assert answer(from_dual_grid(grid)) == 0, "The closed L has no open edge."
    wrong = grid.put(grid.values.clone())
    row, axis = wrong.values[:, 3:].nonzero()[20]
    wrong.values[row, 3 + axis] = 0
    assert answer(from_dual_grid(wrong)) == 4, "One missing square leaves a hole with four edges."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch13.e1": lambda: check_e1(e1),
            "ch13.e2": lambda: check_e2(e2),
            "ch13.e3": lambda: check_e3(e3),
            "ch13.e4": lambda: check_e4(e4, e4_cells),
            "ch13.e5": lambda: check_e5(e5),
        }
    )
