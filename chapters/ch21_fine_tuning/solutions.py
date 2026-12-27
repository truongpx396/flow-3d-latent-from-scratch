# %% [markdown]
# # Worked solutions: fine-tuning a large open 3D model
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all
from flow3d.finetune.lora import Pair
from flow3d.finetune.prepare import copying_sign, nearest

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch21.e1: one step on paper
#
# The first matrix makes 2 · 1 + 1 · 2 = 4 of the input. The error is (0, -1). So the slope is (0, -8), and one step gives (0, 0.16). Now the pair adds 4 · 0.16 = 0.64. More than half of the error is gone after a single step.


# %%
def e1() -> tuple[tuple[float, float], tuple[float, float]]:
    """The second matrix after one step, and the new answer."""
    x, wanted, down, lr = (1.0, 2.0), (1.0, 3.0), (2.0, 1.0), 0.02
    squeezed = down[0] * x[0] + down[1] * x[1]
    slope = [2 * (a - b) * squeezed for a, b in zip(x, wanted, strict=True)]
    up = tuple(-lr * s for s in slope)
    return up, tuple(a + squeezed * u for a, u in zip(x, up, strict=True))


# %% [markdown]
# ## ch21.e2: how small is a pair?
#
# The old matrix grows with inside *times* outside. The pair grows only with inside *plus* outside. So the larger the model, the more we save.


# %%
def e2(inside: int, outside: int, rank: int) -> tuple[int, float]:
    """The weights of a pair, and their share of the old matrix."""
    count = rank * (inside + outside)
    return count, count / (inside * outside)


# %% [markdown]
# ## ch21.e3: spot overfitting from pictures
#
# - **A** copies. The same few objects come again and again, in both rows. It has seen only 4 objects, for 1,200 steps. Its sign of copying is +0.47.
# - **B** is good, although not perfect. It makes the right kinds, and each is different. It has seen 150 objects, for 400 steps. Its sign of copying is -0.06.
# - **C** has stopped too early. It still makes sofas and stools, like the old model. It has seen 150 objects, for only 20 steps.
#
# A single shape of A looks as good as one of B. Only many shapes side by side show the problem.


# %%
def e3() -> dict[str, str]:
    """One word for each of the results A, B and C."""
    return {"A": "copies", "B": "good", "C": "too early"}


# %% [markdown]
# ## ch21.e4: merge the pair into the old layer
#
# The input meets `down` first, so `down` stands on the right side of the product. The merged layer is as large and as fast as the old one. But now you can no longer change the strength.


# %%
def e4(layer: nn.Linear, pair: Pair, strength: float) -> nn.Linear:
    """One layer that does the work of both."""
    merged = nn.Linear(layer.in_features, layer.out_features)
    with torch.no_grad():
        merged.weight.copy_(layer.weight + strength * pair.up.weight @ pair.down.weight)
        merged.bias.copy_(layer.bias)
    return merged


# %% [markdown]
# ## ch21.e5: the best strength
#
# First remove what copies, and only then look for the best. If you mix both numbers into one score, a model with many copies can still win.


# %%
def e5(make, strengths: list[float], training: torch.Tensor, unseen: torch.Tensor, limit: float):
    """The best strength without copying."""
    best, score = 0, -1.0
    for strength in strengths:
        shapes = make(strength)
        if copying_sign(shapes, training, unseen) > limit:
            continue
        if nearest(shapes, unseen) > score:
            best, score = strength, nearest(shapes, unseen)
    return best


# %% [markdown]
# ## Check the solutions

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch21.e1": lambda: check_e1(e1),
            "ch21.e2": lambda: check_e2(e2),
            "ch21.e3": lambda: check_e3(e3),
            "ch21.e4": lambda: check_e4(e4),
            "ch21.e5": lambda: check_e5(e5),
        }
    )
