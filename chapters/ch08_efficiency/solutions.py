# %% [markdown]
# # Worked solutions: efficient training on one GPU
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.train.profile import Parts

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch08.e1: add up the memory
#
# Weights: 10 · 20 + 20 = 220, then 20 · 20 + 20 = 420, then 20 · 5 + 5 = 105. That makes 745.
#
# Kept numbers: 8 · 10 = 80, 8 · 20 = 160, 8 · 20 = 160, and 8 · 5 = 40 for the loss. That makes 440.


# %%
def e1() -> tuple[int, int]:
    """Weights, and kept numbers."""
    return 220 + 420 + 105, 80 + 160 + 160 + 40


# %% [markdown]
# ## ch08.e2: the right tool
#
# Compiling is the tool that is left. It would help too, but it is not the direct answer to any of the four problems.


# %%
def e2() -> list[str]:
    """One tool for each of the four problems."""
    return ["saved codes", "size batches", "checkpointing", "bf16"]


# %% [markdown]
# ## ch08.e3: find the slowest part
#
# The slow part is picking points. It is a loop with many tiny steps, and each step waits for the one before. A faster card would hardly help. It is better to pick the points once and to save them.


# %%
def e3(step: dict) -> str:
    """The name of the slowest part, found by measuring."""
    parts = Parts()
    for _ in range(5):
        for name, work in step.items():
            with parts(name):
                work()
    return parts.slowest()


# %% [markdown]
# ## ch08.e4: repair the accumulation
#
# Each part counts by its share of the shapes. A part with 2 of 10 shapes counts one fifth.


# %%
def e4(loss, batch: torch.Tensor, size: int) -> None:
    """The repaired version."""
    for some in batch.split(size):
        (loss(some) * len(some) / len(batch)).backward()


# %% [markdown]
# ## ch08.e5: codes that are out of date
#
# Five samples find a changed encoder almost surely, because a change moves every code. They do not find a single broken row in the file. A fingerprint finds both, and it needs no encoding.


# %%
def e5(encoder, inputs: torch.Tensor, stored: torch.Tensor) -> bool:
    """True when the stored codes are still right."""
    some = torch.linspace(0, len(inputs) - 1, 5).long()
    return bool(torch.allclose(encoder(inputs[some]), stored[some], atol=1e-4))


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch08.e1": lambda: check_e1(e1),
            "ch08.e2": lambda: check_e2(e2),
            "ch08.e3": lambda: check_e3(e3),
            "ch08.e4": lambda: check_e4(e4),
            "ch08.e5": lambda: check_e5(e5),
        }
    )
