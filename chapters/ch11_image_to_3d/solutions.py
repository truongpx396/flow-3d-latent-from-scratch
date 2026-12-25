# %% [markdown]
# # Worked solutions: from a photo to a 3D shape
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch11.e1: turn the dial
#
# 4 + 2.5 · 2 = 9. The second arrow is the same with and without the photo, so guidance does not change it.


# %%
def e1() -> tuple[float, float]:
    """The two guided arrows."""
    return 4 + 2.5 * (6 - 4), -1 + 2.5 * 0


# %% [markdown]
# ## ch11.e2: how many photos are hidden?
#
# 4,800 of 48,000 photos are hidden. In only 3% of the steps, no photo is hidden. So almost every step also trains the case without a photo.


# %%
def e2() -> tuple[float, float]:
    """Hidden photos in total, and the share of steps without a hidden photo."""
    return 0.1 * 1500 * 32, 0.9**32


# %% [markdown]
# ## ch11.e3: break the background removal
#
# We paint a lamp with a white shade in front of a white wall. The shade is on the outside, so the removal walks right through it. White lamps and white shelves in catalog photos have exactly this problem. A trained remover knows how a lamp looks and keeps the shade.


# %%
def e3() -> tuple[torch.Tensor, torch.Tensor]:
    """A picture that breaks `border_mask`, and the true mask."""
    picture, true = torch.ones(40, 40, 3), torch.zeros(40, 40, dtype=torch.bool)
    true[6:18, 12:28] = True  # the white shade
    true[18:34, 18:22] = True  # the dark foot
    picture[18:34, 18:22] = 0.1
    return picture, true


# %% [markdown]
# ## ch11.e4: does it look at the photo?
#
# The comparison with a wrong partner is the whole trick. One number alone never proves that a model looks.


# %%
def e4(make, photos: torch.Tensor, truth: torch.Tensor) -> bool:
    """True when the right shapes match clearly better than wrong ones."""
    made = make(photos)
    right = overlap(made, truth).mean()
    wrong = overlap(made, truth.roll(1, dims=0)).mean()
    return bool(right > wrong + 0.1)


# %% [markdown]
# ## ch11.e5: guide only in the middle
#
# This also saves time. Outside the middle part, one look at the model is enough. Our version still asks twice, because it is easier to read.


# %%
def e5(without, with_photo, t: torch.Tensor, strength: float, low: float, high: float):
    """Arrows (batch, tokens, channels) for times t (batch,)."""
    middle = (t >= low) & (t <= high)
    each = torch.where(middle, strength, 1.0)[:, None, None]
    return without + each * (with_photo - without)


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch11.e1": lambda: check_e1(e1),
            "ch11.e2": lambda: check_e2(e2),
            "ch11.e3": lambda: check_e3(e3),
            "ch11.e4": lambda: check_e4(e4),
            "ch11.e5": lambda: check_e5(e5),
        }
    )
