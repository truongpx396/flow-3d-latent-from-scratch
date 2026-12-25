# %% [markdown]
# # Exercises: structure first, detail second
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
from flow3d.core.exercises import check_all

# %% [markdown]
# ## ch14.e1 (warm-up): TODO(fill)
#
# TODO(fill): the task.
#
# <details><summary>Hint</summary>
#
# TODO(fill): a nudge, not the answer.
#
# </details>


# %%
def e1() -> int:
    """TODO(fill): what it returns."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Say what is wrong, and what to look at."""
    assert answer() == 1, "TODO(fill)"


# %% [markdown]
# ## Check your answers
#
# Run this cell as often as you like.

# %%
if __name__ == "__main__":
    check_all({"ch14.e1": lambda: check_e1(e1)})
