# %% [markdown]
# # Exercises: your first 3D latent generator
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right. The third task trains a tiny model and needs less than one minute.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap, pieces
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, Latent, build
from flow3d.models.dense_autoencoder import channel_scale
from flow3d.simple.shapes import distance_grids, random_shapes

# %% [markdown]
# ## ch07.e1 (warm-up): one step on paper
#
# The noise is (0, 2), the data is (4, −2) and the time is 0.25. The network answers with the right velocity. Return the mixed point, the velocity, and the point after one step of 0.75.
#
# <details><summary>Hint</summary>
#
# Mixed = 0.75 · noise + 0.25 · data. With the right velocity, the last point is the data.
#
# </details>


# %%
def e1() -> tuple[list[float], list[float], list[float]]:
    """Mixed point, velocity, end point."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Each of the three rows."""
    names, right = ("mixed point", "velocity", "end point"), ([1, 1], [4, -4], [4, -2])
    for name, a, b in zip(names, answer(), right, strict=True):
        same = torch.allclose(torch.tensor(a).float(), torch.tensor(b).float())
        assert same, f"Check the {name}."


# %% [markdown]
# ## ch07.e2 (warm-up): the recipe
#
# Put these steps of making a new shape in the right order: `"decode"`, `"scale back"`, `"noise"`, `"marching cubes"`, `"flow model"`.
#
# <details><summary>Hint</summary>
#
# Start with random numbers and end with a mesh. The scale belongs to the latent.
#
# </details>


# %%
def e2() -> list[str]:
    """Five steps in order."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Start, end and the middle."""
    steps = answer()
    assert steps[0] == "noise" and steps[-1] == "marching cubes", "Check the start and the end."
    assert steps == ["noise", "flow model", "scale back", "decode", "marching cubes"]


# %% [markdown]
# ## ch07.e3 (core): the wrong scale
#
# A friend has written the function `broken_decode`. Their autoencoder works, but every generated shape is wrong. Look at the function, find the mistake, and write a repaired version.
#
# The check trains a small autoencoder first. Then it hands you scaled latents, as a flow model makes them.
#
# <details><summary>Hint</summary>
#
# `scaled = (tokens − mean) / std`. Solve this for `tokens`. Which step is missing or wrong below?
#
# </details>


# %%
def broken_decode(model, scaled: torch.Tensor, mean, std) -> torch.Tensor:
    """Your friend's version. It contains one mistake."""
    return model.decode(Latent((scaled + mean) * std)).values


def e3(model, scaled: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """The repaired version."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """The repaired version must rebuild shapes much better."""
    torch.manual_seed(0)
    chosen = {"name": "dense", "latent_channels": 4, "width": 16}
    model = build("autoencoder", "dense", from_dict({"run": {"seed": 0}, "autoencoder": chosen}))
    shapes = distance_grids(random_shapes(400, 0), 32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = model.loss(GridField(shapes[torch.randint(0, 400, (16,))]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        tokens = model.encode(GridField(shapes[:64])).tokens
        # Other autoencoders have channels of very different size. We imitate that here.
        shift, stretch = torch.tensor([2.0, -2.0, 1.0, 0.0]), torch.tensor([4.0, 3.0, 0.3, 1.0])
        inner, codes = model.decode, tokens * stretch + shift
        model.decode = lambda latent: inner(Latent((latent.raw() - shift) / stretch))
        mean, std = channel_scale(codes)
        scaled = (codes - mean) / std
        good = overlap(answer(model, scaled, mean, std), shapes[:64]).mean().item()
        bad = overlap(broken_decode(model, scaled, mean, std), shapes[:64]).mean().item()
    print(f"  overlap: broken {bad:.2f}, yours {good:.2f}")
    assert good > 0.75, "The shapes are still wrong. Undo the scaling step by step."


# %% [markdown]
# ## ch07.e4 (core): is it copying?
#
# You get new shapes, test shapes and training shapes as distance grids. Return `True` when the model copies. We call it copying when the average overlap of new shapes with their nearest training shape is more than 0.05 higher than that of test shapes.
#
# <details><summary>Hint</summary>
#
# `overlap_matrix(a, b).max(dim=1).values` gives the best overlap of each shape in a with any shape in b.
#
# </details>


# %%
def e4(new: torch.Tensor, test: torch.Tensor, train: torch.Tensor) -> bool:
    """True when the model copies its training shapes."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """One model that copies, and one that does not."""
    counts = enumerate((60, 40, 40))
    train, test, fresh = (distance_grids(random_shapes(n, i, ("box",)), 16) for i, n in counts)
    assert answer(train[:40], test, train), "These shapes come from the training data."
    assert not answer(fresh, test, train), "These shapes are new."


# %% [markdown]
# ## ch07.e5 (stretch): remove the crumbs
#
# A generated shape sometimes has small pieces floating around it. Return the distance grid (n, n, n) with only the largest piece. Set the inside cells of all other pieces to a small positive distance.
#
# <details><summary>Hint</summary>
#
# `skimage.measure.label(full, connectivity=1)` numbers the pieces of a grid of booleans, starting at 1. `numpy.bincount` counts the cells of each number. Ignore number 0, which is the outside.
#
# </details>


# %%
def e5(grid: torch.Tensor) -> torch.Tensor:
    """Only the largest piece."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """A large box with two crumbs."""
    grid = torch.full((16, 16, 16), 0.1)
    grid[4:11, 4:11, 4:11] = -0.1
    clean = grid.clone()
    grid[0, 0, 0] = grid[14, 14, 13:15] = -0.05
    before = grid.clone()
    result = answer(grid)
    assert pieces(result) == 1, "There is still more than one piece."
    assert torch.equal(result < 0, clean < 0), "The large piece must stay as it was."
    assert torch.equal(grid, before), "Do not change the input. Work on a copy."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch07.e1": lambda: check_e1(e1),
            "ch07.e2": lambda: check_e2(e2),
            "ch07.e3": lambda: check_e3(e3),
            "ch07.e4": lambda: check_e4(e4),
            "ch07.e5": lambda: check_e5(e5),
        }
    )
