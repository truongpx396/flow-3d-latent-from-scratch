# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter, not this file.
"""Library code from chapters/ch08_efficiency. Its page explains every line."""

import torch


def size_batches(sizes: list[int], limit: int, seed: int, group: int = 256) -> list[list[int]]:
    """Batches of shape numbers. Shapes x largest size stays below the limit in each of them."""
    if max(sizes) > limit:
        raise ValueError(f"one shape has {max(sizes)} tokens, more than the limit of {limit}")
    random = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(sizes), generator=random).tolist()
    batches = []
    for start in range(0, len(order), group):
        batch = []
        for i in sorted(order[start : start + group], key=lambda i: sizes[i]):
            if (len(batch) + 1) * sizes[i] > limit:  # sizes[i] is the largest so far
                batches.append(batch)
                batch = []
            batch.append(i)
        batches.append(batch)
    return [batches[i] for i in torch.randperm(len(batches), generator=random).tolist()]


def wasted(batches: list[list[int]], sizes: list[int]) -> float:
    """The share of all tokens that is only padding."""
    full = sum(len(batch) * max(sizes[i] for i in batch) for batch in batches)
    return 1 - sum(sizes[i] for batch in batches for i in batch) / full
