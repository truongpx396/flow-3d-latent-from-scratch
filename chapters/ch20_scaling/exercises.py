# %% [markdown]
# # Exercises: planning bigger models
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
from flow3d.core.exercises import check_all
from flow3d.train.planner import CARDS, Plan, plan

# %% [markdown]
# ## ch20.e1 (warm-up): a wider model
#
# In "Work it out on paper", one block with 8 tokens and width 4 needed 4,096 operations for one shape. Now the width is 8. Count again: return the operations of the three steps "prepare", "look" and "think".
#
# <details><summary>Hint</summary>
#
# The formulas are the same. Replace each 4 that stands for the width. The factor 4 in "4 matrices" and in "4 times wider" stays.
#
# </details>


# %%
def e1() -> tuple[int, int, int]:
    """Operations for "prepare", "look" and "think"."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Twice the width: four times, twice and four times the work."""
    prepare, look, think = answer()
    assert prepare == 4096, "8 tokens, 4 matrices of 8 x 8, and 2 operations each."
    assert look == 2048, "Comparing grows only as fast as the width."
    assert think == 8192, "From width 8 to 32 and back."


# %% [markdown]
# ## ch20.e2 (warm-up): unequal workers
#
# Each worker has calculated the *average* gradient of its own examples. But the workers had different numbers of examples. Return the average gradient of the whole batch.
#
# <details><summary>Hint</summary>
#
# The average of two averages is wrong when one of them stands for more examples. Go back to the sums first.
#
# </details>


# %%
def e2(averages: list[float], counts: list[int]) -> float:
    """The average over all examples. counts: how many examples each worker had."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """The example of the lesson, shared in two ways."""
    assert abs(answer([-10.0, -50.0], [2, 2]) + 30) < 1e-9, "This is the example on paper."
    ours = answer([-56 / 3, -64.0], [3, 1])
    assert abs(ours + 30) < 1e-9, "Three examples count three times as much as one."


# %% [markdown]
# ## ch20.e3 (core): how many workers are worth it?
#
# A step takes `step_seconds` on one card. The model has `weights` numbers, and the connection carries `gb_per_second`. Return the *largest* number of workers, from 1 to 16, that still works with at least `least` of the ideal speed. With 4 workers, an ideal team is 4 times as fast.
#
# <details><summary>Hint</summary>
#
# `team_speed` gives the real speed. Import it from `flow3d.train.planner`. Divide it by the number of workers. This share gets smaller with each worker.
#
# </details>


# %%
def e3(step_seconds: float, weights: float, gb_per_second: float, least: float) -> int:
    """The largest useful team."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """A slow and a fast connection."""
    assert answer(1.0, 250e6, 10, 0.8) == 2, "With 10 GB/s, 3 workers reach only 71%."
    assert answer(1.0, 250e6, 200, 0.9) == 12, "A fast connection allows a large team."
    assert answer(0.01, 250e6, 10, 0.8) == 1, "Short steps are not worth sharing."


# %% [markdown]
# ## ch20.e4 (core): decide between two ideas
#
# You want to train a model of size `large`. You have tried the old and the new idea at a few small sizes. Return "old" or "new": the idea with the lower *predicted* loss at the large size.
#
# <details><summary>Hint</summary>
#
# Do not compare the losses at the small sizes. One idea may start worse and still fall faster. Which function of `flow3d.train.planner` draws the line?
#
# </details>


# %%
def e4(sizes: list[float], old: list[float], new: list[float], large: float) -> str:
    """Either "old" or "new"."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Two ideas whose lines cross."""
    old, new = [0.40, 0.30, 0.225], [0.50, 0.34, 0.231]
    assert answer([64, 128, 256], old, new, 1024) == "new", "The new idea falls faster."
    assert answer([64, 128, 256], old, new, 128) == "old", "At small sizes, the old one wins."


# %% [markdown]
# ## ch20.e5 (stretch): plan a run for US$100
#
# You have US$100 and 6,000 chairs. Which card of `CARDS` should you rent, and for how many hours at most? Return the name of the card and the plan that `plan` gives for it. Choose the card with the *widest* model. If several cards reach the same width, take the one with the smallest cost in the bad case.
#
# <details><summary>Hint</summary>
#
# For each card, first calculate how many hours you get for US$100. The cost in the bad case is `hours[1]` times the price.
#
# </details>


# %%
def e5(usd: float, objects: int) -> tuple[str, Plan]:
    """The name of the best card, and its plan."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """The budget must be kept, and no other card may be better."""
    name, ours = answer(100, 6000)
    card = {c.name: c for c in CARDS}[name]
    assert ours.way == "build" and ours.width == 576, "6,000 chairs are enough for width 576."
    assert ours.hours[1] * card.usd <= 70, "Keep back 30% for mistakes."
    for other in CARDS:
        rival = plan(other, 100 / other.usd, 6000)
        cheaper = rival.hours[1] * other.usd < ours.hours[1] * card.usd - 1e-9
        assert not (rival.width == ours.width and cheaper), f"{other.name} is cheaper."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch20.e1": lambda: check_e1(e1),
            "ch20.e2": lambda: check_e2(e2),
            "ch20.e3": lambda: check_e3(e3),
            "ch20.e4": lambda: check_e4(e4),
            "ch20.e5": lambda: check_e5(e5),
        }
    )
