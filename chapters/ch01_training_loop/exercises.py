# %% [markdown]
# # Exercises: tensors and the training loop
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all

# %% [markdown]
# ## ch01.e1 (warm-up): one step on paper
#
# The model guesses `w * x`. Now `x = 3`, the target is 12 and `w = 2`. The learning rate is 0.05. Return four numbers: the loss, the slope, the new weight and the new loss.
#
# <details><summary>Hint</summary>
#
# The slope is 2 · (guess − target) · x. The new weight is the old one minus rate times slope.
#
# </details>


# %%
def e1() -> tuple[float, float, float, float]:
    """Loss, slope, new weight, new loss."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compare with PyTorch."""
    w = torch.tensor(2.0, requires_grad=True)
    loss = (w * 3 - 12) ** 2
    loss.backward()
    new = 2 - 0.05 * w.grad.item()
    right = (loss.item(), w.grad.item(), new, (new * 3 - 12) ** 2)
    names = ("loss", "slope", "new weight", "new loss")
    for name, a, b in zip(names, answer(), right, strict=True):
        assert abs(a - b) < 1e-4, f"The {name} is not right yet."


# %% [markdown]
# ## ch01.e2 (warm-up): predict the shapes
#
# `a` has the shape (4, 100, 3) and `b` has the shape (3,). Return the shapes of these five results, without running them: `a - b`, `a.sum(dim=2)`, `a.mean(dim=(0, 1))`, `a[:, 0]` and `a.flatten(1)`.
#
# <details><summary>Hint</summary>
#
# `sum` and `mean` remove the directions you name. An index such as `0` removes one direction too. `flatten(1)` joins all directions after the first.
#
# </details>


# %%
def e2() -> list[tuple]:
    """Five shapes."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Compare with the real shapes."""
    a, b = torch.zeros(4, 100, 3), torch.zeros(3)
    results = [a - b, a.sum(dim=2), a.mean(dim=(0, 1)), a[:, 0], a.flatten(1)]
    for i, (guess, result) in enumerate(zip(answer(), results, strict=True), 1):
        assert tuple(guess) == tuple(result.shape), f"Shape number {i} is not right yet."


# %% [markdown]
# ## ch01.e3 (core): what is wrong with this learning rate?
#
# Write a function that looks at a list of losses and answers `"too small"`, `"good"` or `"too large"`. It should do what you do when you look at a loss picture. The four rates it is tested with belong to the one-weight model of the lesson.
#
# <details><summary>Hint</summary>
#
# Compare the last loss with the first one. If it grew, the rate is too large. If it is still more than 1% of the first, the rate is too small.
#
# </details>


# %%
def e3(losses: list[float]) -> str:
    """Judge a learning rate from its losses."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Four rates with a known verdict."""
    for rate, right in ((0.002, "too small"), (0.1, "good"), (0.05, "good"), (0.27, "too large")):
        losses = [16 * (1 - 8 * rate) ** (2 * step) for step in range(30)]
        assert answer(losses) == right, f"The rate {rate} is {right}. Look at its losses."


# %% [markdown]
# ## ch01.e4 (core): repair this loop
#
# This loop has two mistakes, and it does not learn. Copy it into `e4` and repair it.
#
# ```python
# for x, y in batches:
#     loss = ((model(x) - y) ** 2).mean()
#     loss.backward()
#     optimizer.zero_grad()
#     optimizer.step()
# ```
#
# <details><summary>Hint</summary>
#
# One mistake is the order. The other one hides in the shapes: `model(x)` has the shape (32, 1), and `y` has the shape (32,). What does broadcasting make of that?
#
# </details>


# %%
def e4(model: nn.Module, batches: list, lr: float) -> None:
    """Train `model` on a list of (x, y) pairs."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """The repaired loop must learn to add three numbers."""
    torch.manual_seed(0)
    inputs = [torch.randn(32, 3) for _ in range(400)]
    model = nn.Linear(3, 1)
    answer(model, [(x, x.sum(dim=1)) for x in inputs], 0.05)
    error = (model.weight - 1).abs().max().item()
    assert error < 0.05, "The model did not learn that every input counts once."


# %% [markdown]
# ## ch01.e5 (stretch): slopes without backward
#
# Find the slope of `function` at every entry of `x`, using only calls of `function`. Push one entry at a time up and down by `tiny`.
#
# <details><summary>Hint</summary>
#
# Make a copy of `x` for each push. The slope is (up − down) / (2 · tiny). Why does nobody train networks like this? Count the calls for a million weights.
#
# </details>


# %%
def e5(function, x: torch.Tensor, tiny: float = 1e-5) -> torch.Tensor:
    """Slopes with the shape of `x`, found by pushing."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Compare with automatic differentiation."""
    x = torch.tensor([[0.5, -1.0], [2.0, 0.1]], dtype=torch.float64, requires_grad=True)

    def function(x):
        """A function with a mixed slope."""
        return (x.sin() * x[0, 0]).sum() + x[1, 0] ** 3

    function(x).backward()
    slopes = answer(function, x.detach())
    assert slopes.shape == x.shape, "Return one slope for every entry."
    assert torch.allclose(slopes, x.grad, atol=1e-6), "Some slopes are wrong."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch01.e1": lambda: check_e1(e1),
            "ch01.e2": lambda: check_e2(e2),
            "ch01.e3": lambda: check_e3(e3),
            "ch01.e4": lambda: check_e4(e4),
            "ch01.e5": lambda: check_e5(e5),
        }
    )
