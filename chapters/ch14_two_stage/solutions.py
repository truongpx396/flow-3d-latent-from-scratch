# %% [markdown]
# # Worked solutions: rough shape first, fine detail second
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch
import torch.nn.functional as F
from skimage.measure import label

from flow3d.core.exercises import check_all
from flow3d.models.sparse.tensor import Sparse

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch14.e1: one stage or two?
#
# In one stage, 32,768 tokens with 16 numbers make 524,288 numbers. In two stages, there are 512 + 3,000 = 3,512 tokens, so 56,192 numbers. That is 9 times less.


# %%
def e1() -> tuple[int, int]:
    """Numbers in one stage, and in two stages."""
    return 32**3 * 16, (512 + 3000) * 16


# %% [markdown]
# ## ch14.e2: who is to blame?
#
# The score falls from 0.97 to 0.71 when stage 2 joins. With stage 1, it falls by only 0.02 more. So stage 2 is the weak part, and better structures would not help now.


# %%
def e2() -> str:
    """The part to improve first."""
    return "stage 2"


# %% [markdown]
# ## ch14.e3: a damaged structure
#
# With 5% of the blocks gone, the overlap is still 0.98. That sounds harmless, but it is not. Every lost block is a hole in the surface or a missing end of a leg, and people see it at once. So never trust one score alone: look at the shapes too.


# %%
def e3(bricks: Sparse, kept: torch.Tensor) -> Sparse:
    """The bricks that lie inside the damaged structure."""
    owner, x, y, z = bricks.cells.unbind(1)
    stay = kept[owner, x // 2, y // 2, z // 2]
    return Sparse(bricks.cells[stay], bricks.values[stay], bricks.size, bricks.batch)


# %% [markdown]
# ## ch14.e4: a second chance
#
# This trick with two limits is old. Image programs use it to follow thin lines.


# %%
def e4(scores: torch.Tensor, second: float) -> torch.Tensor:
    """Which blocks are used, True or False."""
    sure = scores > 0
    wide = F.pad(sure, (1, 1, 1, 1, 1, 1))
    beside = torch.zeros_like(wide)
    for axis in (1, 2, 3):
        for step in (1, -1):
            beside |= wide.roll(step, axis)
    return sure | (beside[:, 1:-1, 1:-1, 1:-1] & (scores > second))


# %% [markdown]
# ## ch14.e5: floating blocks
#
# Be careful with this tool. A set of separate chairs, or a lamp whose thin pole was forgotten, loses real parts.


# %%
def e5(structure: torch.Tensor) -> torch.Tensor:
    """Only the largest group of blocks."""
    groups = torch.from_numpy(label(structure.numpy(), connectivity=1))
    sizes = torch.bincount(groups.flatten())
    sizes[0] = 0  # the empty space does not count
    return groups == sizes.argmax()


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch14.e1": lambda: check_e1(e1),
            "ch14.e2": lambda: check_e2(e2),
            "ch14.e3": lambda: check_e3(e3),
            "ch14.e4": lambda: check_e4(e4),
            "ch14.e5": lambda: check_e5(e5),
        }
    )
