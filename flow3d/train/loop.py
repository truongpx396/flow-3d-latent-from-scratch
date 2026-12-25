# GENERATED from chapters/ch01_training_loop/main.py: edit the chapter, not this file.
"""Library code from chapters/ch01_training_loop. Its page explains every line."""

from collections.abc import Callable

import torch
import torch.nn as nn

from flow3d.core.runs import RunFolder


def save_state(folder: RunFolder, name: str, step: int, model: nn.Module, optimizer) -> None:
    """Save the weights, and what the optimizer remembers about each of them."""
    tensors = {f"model.{k}": v for k, v in model.state_dict().items()}
    for i, memory in optimizer.state_dict()["state"].items():
        tensors |= {f"optimizer.{i}.{k}": torch.as_tensor(v) for k, v in memory.items()}
    folder.save(name, step, tensors, "none")


def load_state(folder: RunFolder, name: str, model: nn.Module, optimizer) -> int:
    """Load a saved state into the model and optimizer. Returns the step to continue with."""
    tensors, facts = folder.load(name)
    weights, memory = {}, {}
    for key, value in tensors.items():
        kind, rest = key.split(".", 1)
        if kind == "model":
            weights[rest] = value
        else:
            i, k = rest.split(".", 1)
            memory.setdefault(int(i), {})[k] = value
    model.load_state_dict(weights)
    optimizer.load_state_dict({**optimizer.state_dict(), "state": memory})
    return int(facts["step"])


def train(
    model: nn.Module,
    loss: Callable[[nn.Module, int], torch.Tensor],
    steps: int,
    lr: float,
    folder: RunFolder | None = None,
    name: str = "model",
    save_every: int = 500,
) -> list[float]:
    """Train a model and return the loss of every step. With a folder it saves and continues."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    start, losses = 0, []
    if folder is not None and folder.checkpoint(name).exists():
        start = load_state(folder, name, model, optimizer)
    for step in range(start, steps):
        value = loss(model, step)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        losses.append(value.item())
        done = step + 1
        if folder is not None and (done % save_every == 0 or done == steps):
            folder.log(name, done, loss=value.item())
            save_state(folder, name, done, model, optimizer)
    return losses
