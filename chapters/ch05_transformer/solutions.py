# %% [markdown]
# # Worked solutions: attention and the diffusion transformer
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import math

import torch

from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch05.e1: shares on paper
#
# The powers are 1 and 54.6, and their sum is 55.6. The shares are 0.02 and 0.98. A difference of 4 already gives almost everything to one token. This is why we scale.


# %%
def e1() -> tuple[float, float]:
    """Two shares that add up to 1."""
    return 0.02, 0.98


# %% [markdown]
# ## ch05.e2: count the pairs
#
# The second example has 64 times more tokens and 4,096 times more pairs. Nobody can pay for that, so large models compress first.


# %%
def e2(n: int, patch: int) -> tuple[int, int]:
    """Number of tokens, and number of pairs."""
    tokens = (n // patch) ** 3
    return tokens, tokens**2


# %% [markdown]
# ## ch05.e3: remove the positions
#
# In the lesson, the model without positions made far fewer good shapes.


# %%
def e3_knows_places(model, x: torch.Tensor, t: torch.Tensor) -> bool:
    """True when shuffling the tokens changes more than the order of the answers."""
    order = torch.randperm(x.shape[1])
    with torch.no_grad():
        return not torch.allclose(model(x[:, order], t), model(x, t)[:, order], atol=1e-4)


def e3_why() -> str:
    """Your explanation."""
    return (
        "Without positions, every cube gets the same instructions, so the model cannot know "
        "that one cube is a corner and another one is the middle."
    )


# %% [markdown]
# ## ch05.e4: from velocity to clean shape
#
# The same formula is in `flow3d.flow.paths` under the name `clean_from`.


# %%
def e4(x: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The guess of the clean data."""
    return x + (1 - t[:, None, None]) * velocity


# %% [markdown]
# ## ch05.e5: hide padding
#
# PyTorch's fast version takes the same mask with the name `attn_mask`.


# %%
def e5(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Attention that ignores empty tokens."""
    match = q @ k.T / math.sqrt(k.shape[-1])
    return match.masked_fill(~real, float("-inf")).softmax(dim=-1) @ v


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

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
