# %% [markdown]
# # Exercises: from photo to 3D on your computer
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.device import seeded
from flow3d.core.exercises import check_all

# %% [markdown]
# ## ch22.e1 (warm-up): memory on paper
#
# A model has several networks. You get the number of weights of each, and the bytes for one weight. Return two numbers in bytes: the memory when all networks are loaded, and the memory when only one is loaded at a time.
#
# <details><summary>Hint</summary>
#
# "Work it out on paper" uses a sum for the first number. For the second, only one network counts.
#
# </details>


# %%
def e1(weights: list[int], bytes_each: int) -> tuple[int, int]:
    """(all loaded, one at a time), in bytes."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The model of the lesson, and a single network."""
    million = 1_000_000
    ours = answer([22 * million, 60 * million, 30 * million], 2)
    assert tuple(ours) == (224 * million, 120 * million), "Compare with the example on paper."
    assert tuple(answer([5], 4)) == (20, 20), "With one network, both numbers are equal."


# %% [markdown]
# ## ch22.e2 (warm-up): which address?
#
# A friend wants to start the demo. Choose the right address for each wish: "127.0.0.1", "0.0.0.0" or "none".
#
# - "only me": only this computer can open the page.
# - "my home": every device in the same network can open it.
# - "everybody": people on the internet use it, safely. This needs more than an address.
#
# <details><summary>Hint</summary>
#
# Read the section "The page", and the optional guide at the end of the lesson.
#
# </details>


# %%
def e2() -> dict[str, str]:
    """For "only me", "my home" and "everybody": an address, or "none"."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """One answer for each wish."""
    ours = answer()
    assert ours["only me"] == "127.0.0.1", "This address always means: this machine."
    assert ours["my home"] == "0.0.0.0", "This address means: listen to every network."
    assert ours["everybody"] == "none", "No address makes a page safe for the whole internet."


# %% [markdown]
# ## ch22.e3 (core): a photo of an unsupported object
#
# You get the distances of good photos that the model has never seen, and the distances of new photos. First find the limit: at least 95% of the good photos must have a distance at or below it, and it should be as low as possible. Then return, for each new photo, one of these words:
#
# - "fine" when the distance is at or below the limit.
# - "warn" when it is above the limit.
# - "refuse" when it is more than 1.5 times the limit.
#
# <details><summary>Hint</summary>
#
# Sort the good distances. With 100 of them, the 95th value is the limit.
#
# </details>


# %%
def e3(good: list[float], new: list[float]) -> list[str]:
    """"fine", "warn" or "refuse" for each new photo."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """100 good photos with the distances 0.01 to 1.00, and four new ones."""
    good = [(i * 37 % 100 + 1) / 100 for i in range(100)]
    ours = list(answer(good, [0.20, 0.95, 0.96, 2.0]))
    assert ours[0] == "fine", "A small distance is fine."
    assert ours[1] == "fine", "The limit is 0.95, and a value at the limit still passes."
    assert ours[2] == "warn", "0.96 lies above the limit."
    assert ours[3] == "refuse", "2.0 is more than 1.5 times the limit."


# %% [markdown]
# ## ch22.e4 (core): lend a network
#
# Write `visit` yourself, for a list of networks. Yield one after another. Each must be on the device while it is in use, and back on "cpu" before the next one arrives.
#
# <details><summary>Hint</summary>
#
# A function with `yield` in a loop continues after the `yield` when the next network is asked for. So move the network back directly after it.
#
# </details>


# %%
def e4(networks: list, device: str):
    """Yield each network while it is on the device."""
    raise NotImplementedError


class Pretend:
    """Stands for a network, and remembers where it is."""

    def __init__(self):
        self.place = "cpu"

    def to(self, device: str) -> "Pretend":
        """Move it."""
        self.place = device
        return self


def check_e4(answer) -> None:
    """Only one network may be on the card at any time."""
    networks = [Pretend() for _ in range(3)]
    seen = 0
    for i, network in enumerate(answer(networks, "card")):
        assert network is networks[i], "Yield the networks in their order."
        assert [n.place for n in networks].count("card") == 1, "Only one may be on the card."
        assert network.place == "card", "The network in use must be on the card."
        seen += 1
    assert seen == 3, "Every network needs its turn."
    assert all(n.place == "cpu" for n in networks), "At the end, all must be back."


# %% [markdown]
# ## ch22.e5 (stretch): more shapes than fit
#
# A user wants `count` shapes, but the memory is enough for only `most` at once. `make(noise)` turns a batch of noise into shapes. Make all shapes in small groups. The result must be exactly the same as in one large batch.
#
# <details><summary>Hint</summary>
#
# If every group drew its own noise with the same seed, the groups would be equal. So draw all the noise first, and then split it.
#
# </details>


# %%
def e5(make, count: int, most: int, seed: int) -> torch.Tensor:
    """All shapes, (count, 4). The noise has the shape (count, 4) and comes from seeded(seed)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Ten shapes in groups of at most four."""
    sizes = []

    def make(noise: torch.Tensor) -> torch.Tensor:
        """A stand-in for a model."""
        sizes.append(len(noise))
        return noise * 2 + 1

    ours = answer(make, 10, 4, 3)
    wanted = torch.randn(10, 4, generator=seeded(3)) * 2 + 1
    assert max(sizes) <= 4, "One group was too large for the memory."
    assert ours.shape == (10, 4), "The user wants all ten shapes."
    assert torch.equal(ours, wanted), "The shapes differ from those of one large batch."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
