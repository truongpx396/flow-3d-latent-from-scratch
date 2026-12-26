# %% [markdown]
# # Worked solutions: fewer steps
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all
from flow3d.distill.landmarks import jump_loss, walk_with_landmarks

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch19.e1: the arrows of a student
#
# The arrow of a jump is the average of the arrows that it replaces.


# %%
def e1(arrows: list[float], jumps: int) -> list[float]:
    """The student's arrows, one for each jump."""
    size = len(arrows) // jumps
    return [sum(arrows[i : i + size]) / size for i in range(0, len(arrows), size)]


# %% [markdown]
# ## ch19.e2: count the looks
#
# Heun needs 2 · 10 - 1 looks. After the last step, nothing is left to look at.


# %%
def e2() -> dict[str, int]:
    """The number of looks for "plain", "guided", "heun" and "student"."""
    return {"plain": 25, "guided": 50, "heun": 19, "student": 4}


# %% [markdown]
# ## ch19.e3: choose from a plot
#
# First decide which loss of quality your users accept. Then the answer follows from the numbers. The other order is dangerous: whoever wants 4 steps will always find a reason for them.


# %%
def e3(measured: dict[int, tuple[float, float]], loss: float) -> int:
    """The number of steps. measured: {steps: (seconds, quality)}."""
    best = max(quality for _, quality in measured.values())
    fine = [steps for steps, (_, quality) in measured.items() if quality >= best - loss - 1e-9]
    return min(fine, key=lambda steps: measured[steps][0])


# %% [markdown]
# ## ch19.e4: how fast can it get?
#
# With a decoder of 1 second, no student can ever make this model more than 6 times faster.


# %%
def e4(generator: float, decoder: float, old: int, new: int) -> float:
    """The old time divided by the new time."""
    return (generator + decoder) / (generator * new / old + decoder)


# %% [markdown]
# ## ch19.e5: a student becomes a teacher
#
# This is the idea behind progressive distillation. Each round halves the number of steps.


# %%
def e5(arrow, model: nn.Module, noise: torch.Tensor) -> nn.Module:
    """The trained model with 2 jumps."""
    paths = walk_with_landmarks(arrow, noise, steps=4, jumps=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(1000):
        optimizer.zero_grad()
        jump_loss(model, paths[torch.randint(len(paths), (256,))]).backward()
        optimizer.step()
    return model


# %% [markdown]
# ## Check the solutions

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch19.e1": lambda: check_e1(e1),
            "ch19.e2": lambda: check_e2(e2),
            "ch19.e3": lambda: check_e3(e3),
            "ch19.e4": lambda: check_e4(e4),
            "ch19.e5": lambda: check_e5(e5),
        }
    )
