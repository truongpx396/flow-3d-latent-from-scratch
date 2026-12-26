# %% [markdown]
# # Exercises: working only where the surface is
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.models.sparse.ops import SparseConv
from flow3d.models.sparse.tensor import Sparse, from_dense
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

# %% [markdown]
# ## ch12.e1 (warm-up): a neighbor by its key
#
# A flat grid has 8 × 8 cells and an empty border, so the width is 10. The key of a cell is 10(x + 1) + (y + 1). The sorted keys of the active cells are 11, 25, 26, 36 and 88.
#
# 1. Which cell (x, y) has the key 36?
# 2. Is its neighbor (x − 1, y) active?
# 3. Is its neighbor (x, y + 1) active?
#
# <details><summary>Hint</summary>
#
# The first digit is x + 1, and the second one is y + 1.
#
# </details>


# %%
def e1() -> tuple[tuple[int, int], bool, bool]:
    """The cell with the key 36, and whether the two neighbors are active."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Take the keys apart again."""
    cell, left, above = answer()
    keys = [11, 25, 26, 36, 88]
    assert tuple(cell) == (36 // 10 - 1, 36 % 10 - 1), "Take one away from both digits."
    assert left is (26 in keys), "One step in x changes the key by 10."
    assert above is (37 in keys), "One step in y changes the key by 1."


# %% [markdown]
# ## ch12.e2 (warm-up): a convolution on three cells
#
# Three cells lie in a row: (0, 0, 0), (0, 0, 1) and (0, 0, 3). They hold the values 1, 2 and 4. The kernel is simple: a cell gets 10 times its own value, plus the value of its neighbor at z + 1, plus the value of its neighbor at z − 1. What are the three new values?
#
# <details><summary>Hint</summary>
#
# The cell (0, 0, 2) is not in the list. So it gives nothing, and it gets nothing.
#
# </details>


# %%
def e2() -> tuple[float, float, float]:
    """The new values of the three cells."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Ask the layer of the lesson."""
    layer = SparseConv(1, 1)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, 1, 1, :, 0] = torch.tensor([1.0, 10.0, 1.0])
        cells = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 3]])
        right = layer(Sparse(cells, torch.tensor([[1.0], [2.0], [4.0]]), 4, 1)).values[:, 0]
    assert torch.allclose(torch.tensor(answer()).float(), right), "Which neighbors exist?"


# %% [markdown]
# ## ch12.e3 (core): memory from an area
#
# You plan a sparse network. An object has a surface with the area `area`, and the cube has the side 1. Cells count as active up to one cell away from the surface. The network has `layers` layers, and each keeps `channels` numbers for every active cell. A number takes 4 bytes. How many gigabytes (1e9 bytes) do these values need for one object?
#
# <details><summary>Hint</summary>
#
# The active cells fill a layer that is two cells thick. Its volume is the area times the thickness. Divide it by the volume of one cell.
#
# </details>


# %%
def e3(area: float, n: int, layers: int, channels: int) -> float:
    """Gigabytes for the values of one object with n cells per side."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """A ball, where the area is known, and the count can be checked."""
    from flow3d.core.conventions import cell_centers

    n, radius = 96, 0.4
    active = ((cell_centers(n).norm(dim=-1) - radius).abs() < 1 / n).sum().item()
    right = active * 10 * 64 * 4 / 1e9
    given = answer(4 * 3.14159 * radius**2, n, 10, 64)
    assert abs(given / right - 1) < 0.05, f"A ball needs {right:.3f} GB, and you say {given:.3f}."
    ratio = answer(2.0, 256, 10, 64) / answer(2.0, 128, 10, 64)
    assert abs(ratio - 4) < 0.01, "Twice the cells per side need four times the memory."


# %% [markdown]
# ## ch12.e4 (core): two lists become one batch
#
# Write a function that joins several lists into one. The first list keeps its object numbers. The numbers of the second one start where the first one ended, and so on. All lists have the same `size`.
#
# <details><summary>Hint</summary>
#
# Only the first column of `cells` changes. If you add the right number to it, the joined list is sorted already.
#
# </details>


# %%
def e4(lists: list[Sparse]) -> Sparse:
    """One batch with the objects of all lists."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Joining single toys must give the same as building all of them at once."""
    grids = furniture_grids(random_furniture(4, 3), 16)
    right = from_dense(grids[:, None], grids.abs() < 1 / 16)
    parts = [grids[:1], grids[1:3], grids[3:]]
    joined = answer([from_dense(p[:, None], p.abs() < 1 / 16) for p in parts])
    assert joined.batch == 4, "Count the objects of all lists."
    assert torch.equal(joined.cells, right.cells), "Look at the object numbers again."
    assert torch.equal(joined.values, right.values), "Keep the values in the same order."


# %% [markdown]
# ## ch12.e5 (stretch): attention in small windows
#
# Attention between all cells of an object is expensive. A cheaper way cuts the cube into windows of `window` cells per side. A cell then looks only at cells in its own window.
#
# Return a list with one number for each cell, so that two cells have the same number exactly when they belong to the same window of the same object. Number the windows 0, 1, 2 and so on, without gaps, in the order of their keys.
#
# <details><summary>Hint</summary>
#
# Divide x, y and z by `window`, as `down` does. Then `unique` gives you the numbers.
#
# </details>


# %%
def e5(x: Sparse, window: int) -> torch.Tensor:
    """The window number of each cell, (count,)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Compare every pair of cells."""
    grids = furniture_grids(random_furniture(2, 5), 16)
    x = from_dense(grids[:, None], grids.abs() < 1 / 16)
    number = answer(x, 4)
    assert number.shape == (len(x),), "Return one number for each cell."
    corner = torch.cat([x.cells[:, :1], x.cells[:, 1:] // 4], dim=1)
    same = (corner[:, None] == corner[None]).all(-1)
    assert torch.equal(number[:, None] == number[None], same), "Some cells are in a wrong window."
    assert sorted(set(number.tolist())) == list(range(int(number.max()) + 1)), "Leave no gaps."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch12.e1": lambda: check_e1(e1),
            "ch12.e2": lambda: check_e2(e2),
            "ch12.e3": lambda: check_e3(e3),
            "ch12.e4": lambda: check_e4(e4),
            "ch12.e5": lambda: check_e5(e5),
        }
    )
