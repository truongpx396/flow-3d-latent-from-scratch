"""The training loop for a network that stores a chair. One thing in this file is wrong."""

import torch

STEPS = 500
BATCH = 1024
RATE = 0.3


def train(model: torch.nn.Module, points: torch.Tensor, truth: torch.Tensor) -> list[float]:
    """Train the model to give the true distance at every point. Returns the loss of each step."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE)
    source = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(STEPS):
        pick = torch.randint(0, len(points), (BATCH,), generator=source)
        loss = (model(points[pick]) - truth[pick]).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses
