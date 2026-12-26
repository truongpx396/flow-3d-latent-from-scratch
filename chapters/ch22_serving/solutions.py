# %% [markdown]
# # Worked solutions: from photo to 3D on your computer
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.device import seeded
from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch22.e1: memory on paper
#
# All networks need the sum. One at a time needs only the largest.


# %%
def e1(weights: list[int], bytes_each: int) -> tuple[int, int]:
    """(all loaded, one at a time), in bytes."""
    return sum(weights) * bytes_each, max(weights) * bytes_each


# %% [markdown]
# ## ch22.e2: which address?
#
# Think twice before you use "0.0.0.0". In a café, "every device in the same network" means strangers.


# %%
def e2() -> dict[str, str]:
    """For "only me", "my home" and "everybody": an address, or "none"."""
    return {"only me": "127.0.0.1", "my home": "0.0.0.0", "everybody": "none"}


# %% [markdown]
# ## ch22.e3: a photo of an unsupported object
#
# Count from the sorted list. The number of photos that must pass is rounded up, so that it is *at least* 95%. We calculate with whole numbers, because 0.95 is not exact in a computer.


# %%
def e3(good: list[float], new: list[float]) -> list[str]:
    """"fine", "warn" or "refuse" for each new photo."""
    must_pass = (95 * len(good) + 99) // 100
    limit = sorted(good)[must_pass - 1]
    return ["fine" if d <= limit else "warn" if d <= 1.5 * limit else "refuse" for d in new]


# %% [markdown]
# ## ch22.e4: lend a network
#
# `try` and `finally` bring the network back even when the work in between fails.


# %%
def e4(networks: list, device: str):
    """Yield each network while it is on the device."""
    for network in networks:
        network.to(device)
        try:
            yield network
        finally:
            network.to("cpu")


# %% [markdown]
# ## ch22.e5: more shapes than fit
#
# This works because the shapes in a batch do not influence each other.


# %%
def e5(make, count: int, most: int, seed: int) -> torch.Tensor:
    """All shapes, (count, 4). The noise has the shape (count, 4) and comes from seeded(seed)."""
    noise = torch.randn(count, 4, generator=seeded(seed))
    return torch.cat([make(part) for part in noise.split(most)])


# %% [markdown]
# ## Check the solutions

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch22.e1": lambda: check_e1(e1),
            "ch22.e2": lambda: check_e2(e2),
            "ch22.e3": lambda: check_e3(e3),
            "ch22.e4": lambda: check_e4(e4),
            "ch22.e5": lambda: check_e5(e5),
        }
    )
