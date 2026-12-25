# %% [markdown]
# # Exercises: efficient training on one GPU
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch
import torch.nn as nn

from flow3d.core.exercises import check_all
from flow3d.train.profile import Parts, kept_bytes

# %% [markdown]
# ## ch08.e1 (warm-up): add up the memory
#
# A network has three layers. They turn 10 numbers into 20, then 20 into 20, and then 20 into 5. There is a `ReLU` between them. The batch has 8 examples, and the loss is the average of the squares.
#
# Return two counts: the number of weights, and the count of kept numbers in the forward pass.
#
# <details><summary>Hint</summary>
#
# A layer from a to b has a · b + b weights. Every layer keeps its input, and the loss keeps the last output. A `ReLU` shares its result with the next layer.
#
# </details>


# %%
def e1() -> tuple[int, int]:
    """Weights, and kept numbers."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Count both with PyTorch."""
    first, second, last = nn.Linear(10, 20), nn.Linear(20, 20), nn.Linear(20, 5)
    net, x = nn.Sequential(first, nn.ReLU(), second, nn.ReLU(), last), torch.randn(8, 10)
    weights, kept = answer()
    assert weights == sum(p.numel() for p in net.parameters()), "Check the number of weights."
    right = kept_bytes(net, lambda: net(x).square().mean()) // 4
    assert kept == right, "Check the kept numbers: one input for each layer, and one for the loss."


# %% [markdown]
# ## ch08.e2 (warm-up): the right tool
#
# Choose one tool for each problem: `"saved codes"`, `"bf16"`, `"checkpointing"`, `"size batches"` or `"compile"`.
#
# 1. A fixed network reads the same photos again in every step.
# 2. Half of all tokens are padding.
# 3. The memory is full, and you accept slower steps.
# 4. The card has many blocks that are made for numbers with 16 bits.
#
# <details><summary>Hint</summary>
#
# One of the five is not needed. Each problem fits the headline of one section.
#
# </details>


# %%
def e2() -> list[str]:
    """One tool for each of the four problems."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """One after the other."""
    right = ["saved codes", "size batches", "checkpointing", "bf16"]
    for number, (given, wanted) in enumerate(zip(answer(), right, strict=True), 1):
        assert given == wanted, f"Look at problem {number} again."


# %% [markdown]
# ## ch08.e3 (core): find the slowest part
#
# Here is the training step of a colleague. They want to buy a faster graphics card. Measure the parts first, and return the name of the slowest one. Do not guess, because the code tries to fool you.
#
# <details><summary>Hint</summary>
#
# Make a stopwatch with `parts = Parts()`. Then call each function inside `with parts(name):`, several times. `parts.slowest()` gives the answer.
#
# </details>


# %%
def colleague() -> dict:
    """The five parts of one step. Each one is a function without inputs."""
    x, weight = torch.randn(200, 256), torch.randn(256, 256)
    points = torch.randn(3000, 3)

    def pick_points() -> torch.Tensor:
        """Take 150 points, each as far as possible from the others."""
        gap, chosen = torch.full((len(points),), 9.0), 0
        for _ in range(150):
            gap = torch.minimum(gap, (points - points[chosen]).norm(dim=-1))
            chosen = int(gap.argmax())
        return gap

    return {
        "read files": lambda: torch.randn(100, 100),
        "pick points": pick_points,
        "large network": lambda: [x @ weight for _ in range(3)],
        "gradients": lambda: [weight @ weight for _ in range(3)],
        "write log": lambda: str(x[0].tolist()),
    }


def e3(step: dict) -> str:
    """The name of the slowest part, found by measuring."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """The real step, and one in which another part is slow."""
    assert answer(colleague()) == "pick points", "Measure every part several times."
    other = {"a": lambda: None, "b": lambda: torch.randn(1500, 1500), "c": lambda: None}
    assert answer(other) == "b", "Your function must measure the step that it gets."
    assert Parts  # the stopwatch of this chapter


# %% [markdown]
# ## ch08.e4 (core): repair the accumulation
#
# This version gives a wrong gradient when the last part is smaller. Write a version that is right for all sizes.
#
# <details><summary>Hint</summary>
#
# `loss(some)` is an average over one part. How much should a part with 2 of 10 shapes count?
#
# </details>


# %%
def broken_accumulation(loss, batch: torch.Tensor, size: int) -> None:
    """Adds up gradients in parts of a fixed size. It contains one mistake."""
    parts = batch.split(size)
    for some in parts:
        (loss(some) / len(parts)).backward()


def e4(loss, batch: torch.Tensor, size: int) -> None:
    """The repaired version."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Compare with one large batch."""
    torch.manual_seed(0)
    net, x = nn.Linear(6, 1), torch.randn(10, 6) + torch.arange(10)[:, None]

    def gradient(run) -> torch.Tensor:
        """The gradient that a function leaves behind."""
        net.zero_grad()
        run()
        return net.weight.grad.clone()

    def loss(some: torch.Tensor) -> torch.Tensor:
        """Average of the squares."""
        return net(some).square().mean()

    right = gradient(lambda: loss(x).backward())
    for size in (5, 4, 3):
        found = gradient(lambda size=size: answer(loss, x, size))
        assert torch.allclose(found, right, rtol=1e-4), f"Wrong for parts of {size} shapes."


# %% [markdown]
# ## ch08.e5 (stretch): codes that are out of date
#
# Somebody has stored codes, and the encoder may have changed since then. There is no fingerprint. Return `True` when the stored codes still belong to this encoder. You may encode only 5 of the inputs, because encoding is slow.
#
# <details><summary>Hint</summary>
#
# Encode a few inputs again, and compare. Take them from different places of the list. Another computer may round a little differently, so use `torch.allclose`.
#
# </details>


# %%
def e5(encoder, inputs: torch.Tensor, stored: torch.Tensor) -> bool:
    """True when the stored codes are still right."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """An unchanged encoder, a changed one, and a count of the work."""
    torch.manual_seed(0)
    network, inputs, seen = nn.Linear(4, 3), torch.randn(500, 4), []

    def encoder(x: torch.Tensor) -> torch.Tensor:
        """Encode, and count."""
        seen.append(len(x) if x.ndim == 2 else 1)
        with torch.no_grad():
            return network(x)

    stored = network(inputs).detach()
    assert answer(encoder, inputs, stored + 1e-7) is True, "These codes are still right."
    assert sum(seen) <= 5, f"You encoded {sum(seen)} inputs, more than 5."
    with torch.no_grad():
        network.weight += 0.01
    assert answer(encoder, inputs, stored) is False, "The encoder has changed."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch08.e1": lambda: check_e1(e1),
            "ch08.e2": lambda: check_e2(e2),
            "ch08.e3": lambda: check_e3(e3),
            "ch08.e4": lambda: check_e4(e4),
            "ch08.e5": lambda: check_e5(e5),
        }
    )
