# GENERATED from chapters/ch19_few_steps/main.py: edit the chapter, not this file.
"""Library code from chapters/ch19_few_steps. Its page explains every line."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def walk_with_landmarks(arrow, noise: torch.Tensor, steps: int, jumps: int) -> torch.Tensor:
    """Walk like `euler`, and keep `jumps` + 1 points of the path: (batch, jumps + 1, ...).

    arrow(x, t) gives the direction. `steps` must be a multiple of `jumps`.
    """
    if steps % jumps:
        raise ValueError(f"{steps} steps cannot be divided into {jumps} equal jumps")
    x, landmarks = noise, [noise]
    for i in range(steps):
        x = x + arrow(x, torch.full((len(x),), i / steps, device=x.device)) / steps
        if (i + 1) % (steps // jumps) == 0:
            landmarks.append(x)
    return torch.stack(landmarks, dim=1)


def jump_loss(arrow, landmarks: torch.Tensor) -> torch.Tensor:
    """How wrong the student's arrow is for one random jump of each path."""
    count, jumps = len(landmarks), landmarks.shape[1] - 1
    row = torch.arange(count, device=landmarks.device)
    k = torch.randint(0, jumps, (count,), device=landmarks.device)
    here, there = landmarks[row, k], landmarks[row, k + 1]
    return F.mse_loss(arrow(here, k / jumps), (there - here) * jumps)
