# %% [markdown]
# # Worked solutions: the 3D speedrun
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch23.e1: what is left?
#
# Turn the money into hours first. Then both limits have the same unit, and the smaller one decides.


# %%
def e1(plan: dict[str, float], usd_per_hour: float, max_hours: float, max_usd: float) -> float:
    """Spare hours. Negative when the plan does not fit."""
    return min(max_hours, max_usd / usd_per_hour) - sum(plan.values())


# %% [markdown]
# ## ch23.e2: find the weakest stage
#
# Each test contains the parts of the test before, plus one more. So the *difference* between two tests belongs to the new part. This is the cheapest way to find out where to work next.


# %%
def e2(packed: float, true_rough: float, full: float) -> str:
    """The stage with the largest loss: "S2", "S5" or "S4"."""
    lost = {"S2": 1 - packed, "S5": packed - true_rough, "S4": true_rough - full}
    return max(lost, key=lost.get)


# %% [markdown]
# ## ch23.e3: pack a flat world
#
# After `reshape`, the axes are (row, row rest, column, column rest, channel). We want both rests together, just before the channels. The way back uses the same `permute`, because it swaps two axes.


# %%
def e3_pack(x: torch.Tensor) -> torch.Tensor:
    """(side, side, channels) to (side/2, side/2, 4 * channels)."""
    half, channels = len(x) // 2, x.shape[2]
    return x.reshape(half, 2, half, 2, channels).permute(0, 2, 1, 3, 4).flatten(2)


def e3_unpack(x: torch.Tensor) -> torch.Tensor:
    """(side/2, side/2, 4 * channels) to (side, side, channels)."""
    half, channels = len(x), x.shape[2] // 4
    apart = x.reshape(half, half, 2, 2, channels).permute(0, 2, 1, 3, 4)
    return apart.reshape(2 * half, 2 * half, channels)


# %% [markdown]
# ## ch23.e4: the card is too slow
#
# The other stages are fixed, so they come first. What remains is shared. We never go above the old steps, because a run that fits needs no change.


# %%
def e4(hours: dict, steps: dict, limit: float, spare: float) -> dict[str, int]:
    """New steps for "S4" and "S5"."""
    now = hours["S4"] + hours["S5"]
    remain = limit - spare - (sum(hours.values()) - now)
    if remain <= 0:
        raise ValueError("the other stages already need all the time")
    share = min(1.0, remain / now)
    return {stage: int(count * share) for stage, count in steps.items()}


# %% [markdown]
# ## ch23.e5: improve one stage, and prove it
#
# The recipe uses Muon with a learning rate of 0.01. With only 30 steps, a fast start matters most. Two seeds are still a small proof. They are enough here, because the difference is large. For a small difference, use more seeds, as in chapter 18.


# %%
def e5() -> list[str]:
    """Changes such as "optim.lr=0.002"."""
    return ["optim.name=muon", "optim.lr=0.01"]


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch23.e1": lambda: check_e1(e1),
            "ch23.e2": lambda: check_e2(e2),
            "ch23.e3": lambda: check_e3(e3_pack, e3_unpack),
            "ch23.e4": lambda: check_e4(e4),
            "ch23.e5": lambda: check_e5(e5),
        }
    )
