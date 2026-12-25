# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

import hashlib

import torch


def groups(similar: torch.Tensor, limit: float) -> list[int]:
    """A group number for each shape. Shapes above the limit share a group, also in chains."""
    group = list(range(len(similar)))
    for i, j in torch.nonzero(similar.triu(diagonal=1) > limit).tolist():
        old, new = max(group[i], group[j]), min(group[i], group[j])
        group = [new if g == old else g for g in group]
    return group


def lucky_number(name: str) -> float:
    """A number in [0, 1) that depends only on the name, and is the same on every computer."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:12], 16) / 16**12


def split(names: list[str], group: list[int], test_share: float = 0.2) -> list[str]:
    """Put each whole group into "train" or "test"."""
    first = {}
    for name, g in zip(names, group, strict=True):
        first.setdefault(g, name)  # the first name speaks for the group
    numbers = {g: lucky_number(name) for g, name in first.items()}
    test = {g for g, number in numbers.items() if number < test_share}
    if not test and len(numbers) > 1:
        test = {min(numbers, key=numbers.get)}  # a small folder still needs a test shape
    return ["test" if g in test else "train" for g in group]
