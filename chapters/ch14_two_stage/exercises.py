# %% [markdown]
# # Exercises: rough shape first, fine detail second
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap
from flow3d.models.sparse.band import band_of, fill
from flow3d.models.sparse.ops import down
from flow3d.models.sparse.tensor import Sparse, to_dense
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

# %% [markdown]
# ## ch14.e1 (warm-up): one stage or two?
#
# A cube has 32 × 32 × 32 blocks, and 3,000 of them are used. A token has 16 numbers.
#
# 1. In one stage, every block gets a token. How many numbers must the model invent?
# 2. In two stages, the structure is squeezed into 512 tokens with 16 numbers each. Then each used block gets a token. How many numbers are that together?
#
# <details><summary>Hint</summary>
#
# Attention does not matter here. Only count tokens, and multiply by 16.
#
# </details>


# %%
def e1() -> tuple[int, int]:
    """Numbers in one stage, and in two stages."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Count them."""
    one, two = answer()
    assert one == 32**3 * 16, "Every block gets a token, also the empty ones."
    assert two == (512 + 3000) * 16, "Add the tokens of both stages first."


# %% [markdown]
# ## ch14.e2 (warm-up): who is to blame?
#
# Somebody trained a large two-stage model and shows you these scores:
#
# | What was used | F-score |
# |---|---|
# | Only the autoencoder | 0.97 |
# | True structure, then stage 2 | 0.71 |
# | Stage 1, then stage 2 | 0.69 |
#
# Which part should they improve first: "autoencoder", "stage 1" or "stage 2"?
#
# <details><summary>Hint</summary>
#
# Look for the largest step down, and ask what is new in that line.
#
# </details>


# %%
def e2() -> str:
    """The part to improve first."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """The largest loss is between two lines of the table."""
    scores = {"autoencoder": 0.97, "stage 2": 0.71, "stage 1": 0.69}
    before, losses = 1.0, {}
    for name, score in scores.items():
        losses[name], before = before - score, score
    assert answer() == max(losses, key=losses.get), "Compare each line with the line above it."


# %% [markdown]
# ## ch14.e3 (core): a damaged structure
#
# How bad is a forgotten block? You get the true detail of some toys as a list `bricks`, and a damaged structure `kept`, (objects, 8, 8, 8), True or False. One block of the structure holds 2 × 2 × 2 bricks.
#
# Return only those bricks whose block is still in the structure. This is the best that a perfect stage 2 could do. The check then builds the shapes and measures the overlap.
#
# <details><summary>Hint</summary>
#
# The block of a brick is its cell divided by 2, without the rest. The first column of `cells` is the object, and it stays as it is.
#
# </details>


# %%
def e3(bricks: Sparse, kept: torch.Tensor) -> Sparse:
    """The bricks that lie inside the damaged structure."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Forget more and more blocks."""
    grids = furniture_grids(random_furniture(6, 2), 64)
    bricks = band_of(grids)
    blocks = down(bricks)
    true = to_dense(blocks.put(torch.ones(len(blocks), 1)))[:, 0] > 0
    chance = torch.rand(true.shape, generator=torch.Generator().manual_seed(0))
    scores = {}
    for share in (0.0, 0.05, 0.2):
        kept = true & (chance >= share)
        left = answer(bricks, kept)
        block = torch.cat([left.cells[:, :1], left.cells[:, 1:] // 2], dim=1)
        assert kept[tuple(block.T)].all(), "Some bricks lie outside the structure."
        many = kept[tuple(torch.cat([bricks.cells[:, :1], bricks.cells[:, 1:] // 2], 1).T)].sum()
        assert len(left) == many, "Some bricks are missing that could stay."
        scores[share] = overlap(fill(left), grids).mean().item()
        print(f"    {share:.0%} of the blocks forgotten: overlap {scores[share]:.2f}")
    assert scores[0.0] > 0.99 and scores[0.2] < scores[0.05] < scores[0.0]


# %% [markdown]
# ## ch14.e4 (core): a second chance
#
# Thin parts often get scores just below 0, so they are forgotten. But a leg is a chain of blocks: usually the block above is a clear "yes".
#
# Write a function that takes scores, (objects, side, side, side). Say "yes" to every block with a score above 0. Also say "yes" to a block with a score above `second`, when one of its 6 direct neighbors has a score above 0.
#
# <details><summary>Hint</summary>
#
# Make a cube of the sure blocks, with an empty border on all sides (`torch.nn.functional.pad`). Then `roll` it by one step in each of the 6 directions.
#
# </details>


# %%
def e4(scores: torch.Tensor, second: float) -> torch.Tensor:
    """Which blocks are used, True or False."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """A leg with a weak spot, and a weak block that is alone."""
    scores = torch.full((1, 4, 4, 4), -9.0)
    scores[0, 1, :, 1] = torch.tensor([3.0, -0.5, 2.0, 4.0])
    scores[0, 3, 0, 3] = -0.5  # alone
    scores[0, 1, 0, 0] = -2.0  # next to a sure block, but too weak
    scores[0, 0, 3, 1] = -0.5  # next to a sure block
    used = answer(scores.clone(), -1.0)
    assert used[0, 1, :, 1].all(), "The leg must be complete."
    assert not used[0, 3, 0, 3], "A weak block without a sure neighbor stays out."
    assert not used[0, 1, 0, 0], "This score is below the second limit."
    assert used[0, 0, 3, 1], "Look at all 6 directions."
    edge = torch.full((1, 4, 4, 4), -0.5)
    edge[0, 0, 0, 0] = 1.0
    assert answer(edge, -1.0).sum() == 4, "The cube has no neighbors on its other side."


# %% [markdown]
# ## ch14.e5 (stretch): floating blocks
#
# A structure sometimes has a few blocks in the air, far away from the object. Write a function that keeps only the largest connected group of blocks in one structure, (side, side, side). Blocks are connected when they share a side.
#
# <details><summary>Hint</summary>
#
# `skimage.measure.label` with `connectivity=1` gives a number to each group. `torch.bincount` counts the blocks of each. The number 0 is the empty space.
#
# </details>


# %%
def e5(structure: torch.Tensor) -> torch.Tensor:
    """Only the largest group of blocks."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """A table with two floating blocks."""
    structure = torch.zeros(8, 8, 8, dtype=torch.bool)
    structure[2:6, 4, 2:6] = True
    structure[2, 0:4, 2] = structure[5, 0:4, 5] = True
    table = structure.clone()
    structure[0, 7, 0] = structure[0, 7, 1] = True
    structure[1, 3, 1] = True  # touches the leg only with an edge
    assert torch.equal(answer(structure.clone()), table), "Keep the table, and nothing else."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
