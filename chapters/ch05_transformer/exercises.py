# %% [markdown]
# # Exercises: attention and the diffusion transformer
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.nn.attention import attention
from flow3d.nn.dit import DiffusionTransformer

# %% [markdown]
# ## ch05.e1 (warm-up): shares on paper
#
# The query is (0, 4). The keys are (1, 0) and (0, 1). To keep the numbers simple, leave out the scaling step. Return the two shares, rounded to two digits.
#
# <details><summary>Hint</summary>
#
# The matches are 0 and 4. e⁰ is 1, and e⁴ is about 54.6.
#
# </details>


# %%
def e1() -> tuple[float, float]:
    """Two shares that add up to 1."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compare with softmax."""
    right = torch.tensor([0.0, 4.0]).softmax(0).tolist()
    first, second = answer()
    assert abs(first + second - 1) < 0.011, "The shares must add up to 1."
    assert abs(first - right[0]) < 0.006, "Divide each power of e by the sum of both."


# %% [markdown]
# ## ch05.e2 (warm-up): count the pairs
#
# A grid has `n` cells per side and is cut into cubes with `patch` cells per side. How many tokens are there, and how many pairs does attention compare?
#
# <details><summary>Hint</summary>
#
# There are n / patch cubes along each of the three sides.
#
# </details>


# %%
def e2(n: int, patch: int) -> tuple[int, int]:
    """Number of tokens, and number of pairs."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """This chapter, and a finer cut."""
    assert tuple(answer(16, 4)) == (64, 4096), "This chapter has 64 tokens and 4,096 pairs."
    assert tuple(answer(32, 2)) == (4096, 4096**2), "Each token looks at every token."


# %% [markdown]
# ## ch05.e3 (core): remove the positions
#
# Write a test that finds out whether a model knows the places of its tokens. It returns `True` when the order matters. Then explain in one or two sentences why a grid model without positions makes bad shapes.
#
# <details><summary>Hint</summary>
#
# Shuffle the tokens with `torch.randperm`. Compare `model(x[:, order], t)` with `model(x, t)[:, order]`. If both are equal, the model is blind to places.
#
# </details>


# %%
def e3_knows_places(model, x: torch.Tensor, t: torch.Tensor) -> bool:
    """True when shuffling the tokens changes more than the order of the answers."""
    raise NotImplementedError


def e3_why() -> str:
    """Your explanation."""
    raise NotImplementedError


def check_e3(knows_places, why) -> None:
    """One model with positions, and one without."""
    torch.manual_seed(0)
    x, t = torch.randn(2, 64, 8), torch.rand(2)
    for side in (4, 0):
        model = DiffusionTransformer(8, 48, 1, 4, side=side)
        with torch.no_grad():
            for p in model.parameters():
                p += 0.05 * torch.randn_like(p)  # a new model would output only zeros
        assert knows_places(model, x, t) == (side == 4), f"Wrong answer for side={side}."
    assert len(why().split()) >= 8, "Explain it in a full sentence."


# %% [markdown]
# ## ch05.e4 (core): from velocity to clean shape
#
# A network predicts the velocity, but you want to see the clean shape that it has in mind. You get the noisy input `x`, the velocity and the times `t` with the shape (batch,). Return the clean guess.
#
# This makes a nice picture during training: you can watch what the model believes at every step.
#
# <details><summary>Hint</summary>
#
# From x to the end of the path, there is 1 − t of the way left. Give t two more dimensions with `t[:, None, None]`.
#
# </details>


# %%
def e4(x: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The guess of the clean data."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """A path with a known end."""
    torch.manual_seed(1)
    noise, data, t = torch.randn(4, 64, 8), torch.randn(4, 64, 8), torch.rand(4)
    way = t[:, None, None]
    x = (1 - way) * noise + way * data
    assert torch.allclose(answer(x, data - noise, t), data, atol=1e-5), "This is not the end."


# %% [markdown]
# ## ch05.e5 (stretch): hide padding
#
# In chapter 13, shapes have different numbers of tokens. Short lists are filled up with empty tokens, and nobody should listen to those. Write attention with a mask: `real` has the shape (tokens,) and is `True` for real tokens.
#
# <details><summary>Hint</summary>
#
# Set the match with an empty token to minus infinity before the softmax. e to the power of minus infinity is 0. `match.masked_fill(~real, float("-inf"))` does it.
#
# </details>


# %%
def e5(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Attention that ignores empty tokens."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """The result must not depend on the empty tokens."""
    torch.manual_seed(2)
    q, k, v = torch.randn(5, 8), torch.randn(7, 8), torch.randn(7, 3)
    real = torch.tensor([True] * 4 + [False] * 3)
    right = attention(q, k[:4], v[:4])[0]
    k[4:], v[4:] = 1000.0, -1000.0
    assert torch.allclose(answer(q, k, v, real), right, atol=1e-5), "Empty tokens still count."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch05.e1": lambda: check_e1(e1),
            "ch05.e2": lambda: check_e2(e2),
            "ch05.e3": lambda: check_e3(e3_knows_places, e3_why),
            "ch05.e4": lambda: check_e4(e4),
            "ch05.e5": lambda: check_e5(e5),
        }
    )
