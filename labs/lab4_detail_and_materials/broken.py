"""Finds the place of points inside the blocks of a rough structure. One thing is wrong."""

import torch


def split_up(points: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For training: the block of each point (count, 3), and its place in this block, -1 to 1.

    The cube from -0.5 to 0.5 has `side` blocks along each edge.
    """
    steps = (points + 0.5) * side
    blocks = steps.floor().clamp(0, side - 1)
    return blocks.long(), 2 * (steps - blocks) - 1


def fine_points(blocks: torch.Tensor, side: int, fine: int) -> torch.Tensor:
    """For the finished shape: the centers of `fine`³ cells in each block, (blocks, fine³, 3)."""
    step = (torch.arange(fine) + 0.5) / fine
    inner = torch.cartesian_prod(step, step, step)
    return (blocks[:, None] + inner) / side - 0.5


def inside(points: torch.Tensor, blocks: torch.Tensor, side: int) -> torch.Tensor:
    """For the finished shape: the place of each point in its block, from -1 to 1."""
    center = blocks / side - 0.5
    return 2 * side * (points - center)
