# %% [markdown]
# # Exercises: from a photo to a 3D shape
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.data.background import border_mask
from flow3d.models.image_guidance import follow

# %% [markdown]
# ## ch11.e1 (warm-up): turn the dial
#
# Without a photo, two numbers have the arrows 4 and −1. With the photo, they have the arrows 6 and −1. Return both arrows for a strength of 2.5.
#
# <details><summary>Hint</summary>
#
# The photo adds 2 to the first arrow and nothing to the second.
#
# </details>


# %%
def e1() -> tuple[float, float]:
    """The two guided arrows."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compare with the function of this chapter."""
    right = follow(torch.tensor([4.0, -1.0]), torch.tensor([6.0, -1.0]), 2.5)
    assert torch.allclose(torch.tensor(answer()), right), "Without + strength · (with − without)."


# %% [markdown]
# ## ch11.e2 (warm-up): how many photos are hidden?
#
# A training runs for 1,500 steps with 32 photos in each step. The drop rate is 0.1.
#
# Return two numbers: how many photos are hidden during the training on average, and the share of steps in which *no* photo is hidden.
#
# <details><summary>Hint</summary>
#
# Each photo stays with a chance of 0.9. All 32 stay with a chance of 0.9 to the power of 32.
#
# </details>


# %%
def e2() -> tuple[float, float]:
    """Hidden photos in total, and the share of steps without a hidden photo."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Both numbers, with a little room for rounding."""
    hidden, share = answer()
    assert abs(hidden - 0.1 * 1500 * 32) < 1, "Count all photos first, then take a tenth."
    assert abs(share - 0.9**32) < 0.002, "All 32 photos of a step must stay."


# %% [markdown]
# ## ch11.e3 (core): break the background removal
#
# You learn a tool best when you break it. Paint a picture for which `border_mask` goes wrong: it must throw away more than a quarter of the object. The object must be in one piece and may not touch the border of the picture.
#
# Return the picture (40, 40, 3) with numbers from 0 to 1, and the true mask (40, 40), which is `True` on the object.
#
# When it works, think about real furniture that has this problem.
#
# <details><summary>Hint</summary>
#
# The function removes everything that has the color of the border and is connected to it. What if a part of the object has almost this color, and lies on its outside?
#
# </details>


# %%
def e3() -> tuple[torch.Tensor, torch.Tensor]:
    """A picture that breaks `border_mask`, and the true mask."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """The object must be fair, and the tool must lose a quarter of it."""
    from skimage.measure import label

    picture, true = answer()
    assert picture.shape == (40, 40, 3) and true.shape == (40, 40), "Check the shapes."
    assert picture.min() >= 0 and picture.max() <= 1, "Use colors from 0 to 1."
    assert true.sum() >= 100, "Make the object larger."
    edge = torch.cat([true[0], true[-1], true[:, 0], true[:, -1]])
    assert not edge.any(), "The object may not touch the border."
    assert label(true.numpy(), connectivity=1).max() == 1, "The object must be in one piece."
    lost = (true & ~border_mask(picture)).sum() / true.sum()
    assert lost > 0.25, f"The tool lost only {lost:.0%} of the object."


# %% [markdown]
# ## ch11.e4 (core): does it look at the photo?
#
# Write a test for any model. `make(photos)` returns one shape for each photo, as distance grids. `truth` holds the shapes in the photos. Return `True` when the model looks at the photos.
#
# The shapes of some kinds are similar, so a model without eyes gets some overlap by luck. Ask for a gap of at least 0.1.
#
# <details><summary>Hint</summary>
#
# `overlap(a, b)` from `flow3d.core.metrics` compares shapes in the same order. `truth.roll(1, dims=0)` gives every photo a wrong partner.
#
# </details>


# %%
def e4(make, photos: torch.Tensor, truth: torch.Tensor) -> bool:
    """True when the right shapes match clearly better than wrong ones."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """A model that looks, one that always makes the same, and one that mixes its photos up."""
    from flow3d.core.conventions import cell_centers

    x = cell_centers(16)
    sizes = torch.linspace(0.12, 0.45, 8)
    truth = torch.stack([(x / x.new_tensor([1, s * 2, 1])).norm(dim=-1) - s for s in sizes])
    photos = sizes[:, None, None, None].expand(-1, 3, 4, 4)

    def looks(p: torch.Tensor) -> torch.Tensor:
        """Reads the size from the photo."""
        return truth[(p[:, 0, 0, 0, None] - sizes).abs().argmin(dim=1)]

    assert answer(looks, photos, truth) is True, "This model looks at the photo."
    assert answer(lambda p: truth[4:5].expand(8, -1, -1, -1), photos, truth) is False, "Luck!"
    assert answer(lambda p: truth[[4, 5, 6, 7, 0, 1, 2, 3]], photos, truth) is False, "Mixed up."


# %% [markdown]
# ## ch11.e5 (stretch): guide only in the middle
#
# Close to the start, everything is noise, and strong guidance pushes all shapes in the same direction. Close to the end, the shape is finished, and guidance only sharpens mistakes. So some models guide only in the middle of the way.
#
# Return the arrow for every shape of a batch. Use `strength` where t lies between `low` and `high`, both included. Use the normal arrow with the photo everywhere else.
#
# <details><summary>Hint</summary>
#
# A strength of 1 gives the normal arrow. Build one strength for each shape with `torch.where`, and give it two extra dimensions with `[:, None, None]`.
#
# </details>


# %%
def e5(without, with_photo, t: torch.Tensor, strength: float, low: float, high: float):
    """Arrows (batch, tokens, channels) for times t (batch,)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Before, inside and after the middle part."""
    torch.manual_seed(0)
    a, b, t = torch.randn(5, 3, 2), torch.randn(5, 3, 2), torch.tensor([0.0, 0.2, 0.5, 0.8, 0.95])
    found = answer(a, b, t, 4.0, 0.2, 0.8)
    assert found.shape == a.shape, "Keep the shape of the arrows."
    assert torch.allclose(found[0], b[0]) and torch.allclose(found[4], b[4]), "No guidance there."
    right = a[1:4] + 4 * (b[1:4] - a[1:4])
    assert torch.allclose(found[1:4], right, atol=1e-5), "Guide between low and high."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
