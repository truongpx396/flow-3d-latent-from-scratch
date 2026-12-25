# %% [markdown]
# # Worked solutions: flow matching
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all

from exercises import EXACT, NOISE, check_e1, check_e2, check_e3, check_e4

# %% [markdown]
# ## ch04.e1: four steps on paper
#
# The arrow is (0 − 8, 4 − 0) = (−8, 4). One quarter of it is (−2, 1). Add it four times to (8, 0).


# %%
def e1() -> list[tuple[float, float]]:
    """The four places, worked out on paper."""
    return [(6, 1), (4, 2), (2, 3), (0, 4)]


# %% [markdown]
# ## ch04.e2: swap the direction of time
#
# We arrive at the noise that the point came from. The arrows form one current, and a current can be followed both ways. So every data point has its own noise point. The same walk with a model that expects time to run forward would give garbage: it would ask for arrows at the wrong time.


# %%
def e2(model, data: torch.Tensor, steps: int) -> torch.Tensor:
    """Walk from data back to noise."""
    x = data
    for i in range(steps, 0, -1):
        t = torch.full((len(x),), i / steps, dtype=x.dtype)
        x = x - model(x, t, None) / steps
    return x


# %% [markdown]
# ## ch04.e3: as few steps as possible
#
# We stop at the first number that is good enough. Heun needs 8 steps, which is 16 looks. Euler needs 32 looks. So Heun is twice as fast for this limit.


# %%
def e3(sampler, choices: list[int], limit: float) -> int | None:
    """The smallest good number of steps for a sampler."""
    from exercises import bell_velocity

    for steps in sorted(choices):
        if (sampler(bell_velocity, NOISE, steps) - EXACT).abs().max() < limit:
            return steps
    return None


# %% [markdown]
# ## ch04.e4: steps of different sizes
#
# In this problem the arrows turn the most in the second half, around `t = 0.8`. So we take longer steps at the start and shorter ones later. For other data the best place can differ.


# %%
def e4(model, noise: torch.Tensor, times: list[float]) -> torch.Tensor:
    """Euler's method with your own times."""
    x = noise
    for now, later in zip(times[:-1], times[1:], strict=True):
        t = torch.full((len(x),), now, dtype=x.dtype)
        x = x + (later - now) * model(x, t, None)
    return x


def e4_times() -> list[float]:
    """Longer steps first, shorter steps around t = 0.8."""
    return [0, 0.2, 0.38, 0.53, 0.65, 0.75, 0.84, 0.92, 1]


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch04.e1": lambda: check_e1(e1),
            "ch04.e2": lambda: check_e2(e2),
            "ch04.e3": lambda: check_e3(e3),
            "ch04.e4": lambda: check_e4(e4, e4_times),
        }
    )
