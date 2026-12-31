# %% [markdown]
# # Exercises: fine-tuning a large open 3D model
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all
from flow3d.finetune.lora import Pair

# %% [markdown]
# ## ch21.e1 (warm-up): one step on paper
#
# An old layer passes (1, 2) on without a change. We want (1, 3). The first matrix of the pair is (2, 1), and the second starts with (0, 0). The loss is the sum of the squared errors, as in "Work it out on paper". The learning rate is 0.02.
#
# Return the second matrix after one step, and the new answer of the layer with its pair.
#
# <details><summary>Hint</summary>
#
# What does the first matrix make of the input? The slope is 2 · error · this number.
#
# </details>


# %%
def e1() -> tuple[tuple[float, float], tuple[float, float]]:
    """The second matrix after one step, and the new answer."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The same steps as in the lesson, with other numbers."""
    up, new = answer()
    assert abs(up[0]) < 1e-9, "The first number was already right, so nothing pulls at it."
    assert abs(up[1] - 0.16) < 1e-9, "The input becomes 4, the error is -1, so the slope is -8."
    assert abs(new[1] - 2.64) < 1e-9, "The pair adds 4 times the second matrix."


# %% [markdown]
# ## ch21.e2 (warm-up): how small is a pair?
#
# A layer turns `inside` numbers into `outside` numbers. Return the weights of a pair with this `rank`, and its share of the weights of the old matrix.
#
# <details><summary>Hint</summary>
#
# The first matrix goes from `inside` to `rank`, and the second from `rank` to `outside`. Neither of them has other weights.
#
# </details>


# %%
def e2(inside: int, outside: int, rank: int) -> tuple[int, float]:
    """The weights of a pair, and their share of the old matrix."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """A square matrix, and one that is wider on one side."""
    count, share = answer(2048, 2048, 16)
    assert count == 65_536 and abs(share - 1 / 64) < 1e-9, "This is the example of the lesson."
    count, share = answer(1024, 4096, 32)
    assert count == 163_840, "Add both sides, then multiply by the rank."
    assert abs(share - 0.0390625) < 1e-9, "The old matrix has 1,024 x 4,096 weights."


# %% [markdown]
# ## ch21.e3 (core): spot overfitting from pictures
#
# Somebody wants a model that makes only chairs, shelves and tables. So the same old model was fine-tuned three times, with different settings. For each result, the upper row shows eight new shapes. The lower row shows the training object that is closest to each of them.
#
# ![Three results. Each has a row of new shapes and a row of the closest training chairs](images/e3.png)
#
# Return one word for each result: "good", "copies" or "too early". The words "too early" stand for a model that still makes other things.
#
# <details><summary>Hint</summary>
#
# First look for shapes that are neither chairs, shelves nor tables. Then count: how many *different* objects do you see in each lower row?
#
# </details>


# %%
def e3() -> dict[str, str]:
    """One word for each of the results A, B and C."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """One of each kind."""
    words = answer()
    assert set(words) == {"A", "B", "C"}, "Give a word for A, B and C."
    assert words["C"] == "too early", "Look for the one with sofas and stools."
    assert words["A"] == "copies", "One result repeats the same few objects again and again."
    assert words["B"] == "good", "The right kinds of objects, and many different ones."


# %% [markdown]
# ## ch21.e4 (core): merge the pair into the old layer
#
# For sharing or for speed, you can put the pair into the old matrix. Then nobody needs the extra code. Return a *new* layer that gives the same answers as the old layer with its pair at this strength. Do not change the old layer.
#
# <details><summary>Hint</summary>
#
# The pair first multiplies by `down`, and then by `up`. Two matrices after each other are the same as a single one: their product. In which order must you multiply them?
#
# </details>


# %%
def e4(layer: nn.Linear, pair: Pair, strength: float) -> nn.Linear:
    """One layer that does the work of both."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """The merged layer must agree with the two parts."""
    torch.manual_seed(0)
    layer, pair, x = nn.Linear(6, 4), Pair(6, 4, rank=2), torch.randn(5, 6)
    nn.init.normal_(pair.up.weight)
    before = layer.weight.clone()
    with torch.no_grad():
        for strength in (1.0, 0.5):
            wanted = layer(x) + strength * pair(x)
            merged = answer(layer, pair, strength)
            assert torch.allclose(merged(x), wanted, atol=1e-5), f"Wrong at strength {strength}."
    assert torch.equal(layer.weight, before), "The old layer must stay as it was."


# %% [markdown]
# ## ch21.e5 (stretch): the best strength
#
# `make(strength)` gives you shapes of a fine-tuned model as grids. Return the strength that is best: among all strengths whose sign of copying is at most `limit`, take the one whose shapes are closest to the *unseen* objects. If no strength is good enough, return 0.
#
# <details><summary>Hint</summary>
#
# The functions `nearest` and `copying_sign` in `flow3d.finetune.prepare` do the measuring. Make the shapes only once for each strength, because this is the slow part.
#
# </details>


# %%
def e5(make, strengths: list[float], training: torch.Tensor, unseen: torch.Tensor, limit: float):
    """The best strength without copying."""
    raise NotImplementedError


def balls(*sizes: float) -> torch.Tensor:
    """Balls of these sizes as grids. They stand for shapes that are easy to compare."""
    axis = torch.linspace(-0.5, 0.5, 24)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([(x**2 + y**2 + z**2).sqrt() - size for size in sizes])


def check_e5(answer) -> None:
    """A pretend model: its balls shrink from 0.45 to the training size of 0.25."""
    calls = []

    def make(strength: float) -> torch.Tensor:
        """The new shapes for one strength."""
        calls.append(strength)
        return balls(0.45 - 0.2 * strength)

    training, unseen, tries = balls(0.25), balls(0.32), [0.0, 0.25, 0.5, 0.75, 1.0]
    best = answer(make, tries, training, unseen, 0.5)
    assert best == 0.75, "Without a strict limit, 0.75 comes closest to the unseen size."
    assert len(calls) == len(tries), "Make the shapes once for each strength."
    assert answer(make, tries, training, unseen, 0.0) == 0.5, "Now 0.75 is too close to training."
    assert answer(make, [1.0], training, unseen, 0.0) == 0, "Nothing is good enough."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch21.e1": lambda: check_e1(e1),
            "ch21.e2": lambda: check_e2(e2),
            "ch21.e3": lambda: check_e3(e3),
            "ch21.e4": lambda: check_e4(e4),
            "ch21.e5": lambda: check_e5(e5),
        }
    )
