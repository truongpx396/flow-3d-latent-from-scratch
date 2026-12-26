# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter, not this file.
"""Library code from chapters/ch08_efficiency. Its page explains every line."""

import torch


def gradients_in_parts(loss, batch: torch.Tensor, parts: int) -> float:
    """Add up the gradients of a batch in several parts. Returns the loss of the whole batch."""
    total = 0.0
    for some in batch.chunk(parts):
        value = loss(some) * len(some) / len(batch)
        value.backward()  # adds to the gradients that are already there
        total += value.item()
    return total
