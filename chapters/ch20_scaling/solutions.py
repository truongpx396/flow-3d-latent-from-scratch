# %% [markdown]
# # Worked solutions: planning bigger models
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
from flow3d.core.exercises import check_all
from flow3d.train.planner import CARDS, Plan, plan, predict, team_speed

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch20.e1: a wider model
#
# Together 14,336 operations instead of 4,096. This is 3.5 times as much, not quite 4 times, because comparing the tokens grows more slowly.


# %%
def e1() -> tuple[int, int, int]:
    """Operations for "prepare", "look" and "think"."""
    prepare = 8 * 4 * (2 * 8 * 8)
    look = 2 * 8 * 8 * (2 * 8)
    think = 8 * (2 * 8 * 32 + 2 * 32 * 8)
    return prepare, look, think


# %% [markdown]
# ## ch20.e2: unequal workers
#
# Multiply each average by its number of examples. This gives back the sums, and sums may always be added up.


# %%
def e2(averages: list[float], counts: list[int]) -> float:
    """The average over all examples. counts: how many examples each worker had."""
    total = sum(a * n for a, n in zip(averages, counts, strict=True))
    return total / sum(counts)


# %% [markdown]
# ## ch20.e3: how many workers are worth it?
#
# The share of the ideal speed falls with every worker. So the last one that is good enough is the answer. Notice how much the length of a step matters: a team pays off for large models and large batches.


# %%
def e3(step_seconds: float, weights: float, gb_per_second: float, least: float) -> int:
    """The largest useful team."""
    good = []
    for k in range(1, 17):
        share = team_speed(k, step_seconds, weights, gb_per_second) / k
        if share >= least:
            good.append(k)
    return max(good)


# %% [markdown]
# ## ch20.e4: decide between two ideas
#
# The new idea loses at all three small sizes, and still wins at the large one. Compare the lines, not the points. In real life, check it with one more size before you pay for the full run.


# %%
def e4(sizes: list[float], old: list[float], new: list[float], large: float) -> str:
    """Either "old" or "new"."""
    better = predict(sizes, new, large) < predict(sizes, old, large)
    return "new" if better else "old"


# %% [markdown]
# ## ch20.e5: plan a run for US$100
#
# Here the number of chairs limits the width, and not the money. So all fast cards reach the same width, and the price decides. With more chairs, the answer could change.


# %%
def e5(usd: float, objects: int) -> tuple[str, Plan]:
    """The name of the best card, and its plan."""
    offers = [(card, plan(card, usd / card.usd, objects)) for card in CARDS]
    card, best = min(offers, key=lambda o: (-o[1].width, o[1].hours[1] * o[0].usd))
    return card.name, best


# %% [markdown]
# ## Check the solutions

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
