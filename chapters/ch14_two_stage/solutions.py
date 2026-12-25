# %% [markdown]
# # Solutions: structure first, detail second
#
# Try the exercises first. The checks are the same as in exercises.py.

# %%
from flow3d.core.exercises import check_all

# %% [markdown]
# ## ch14.e1 (warm-up): TODO(fill)
#
# TODO(fill): explain the answer in two or three sentences.


# %%
def e1() -> int:
    """TODO(fill): what it returns."""
    return 1  # TODO(fill)


def check_e1(answer) -> None:
    """Say what is wrong, and what to look at."""
    assert answer() == 1, "TODO(fill)"


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all({"ch14.e1": lambda: check_e1(e1)})
