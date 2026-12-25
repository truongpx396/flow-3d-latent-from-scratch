# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter, not this file.
"""Library code from chapters/ch08_efficiency. Its page explains every line."""

import torch


def even_out(update: torch.Tensor, rounds: int = 5) -> torch.Tensor:
    """Change a matrix so that it pushes about equally in all directions."""
    tall = update.shape[0] > update.shape[1]
    x = update.T if tall else update
    x = x / x.norm().clamp(min=1e-7)
    for _ in range(rounds):  # x -> 3.4445 x - 4.7750 x³ + 2.0315 x⁵, for the strengths
        square = x @ x.T
        x = 3.4445 * x + (-4.7750 * square + 2.0315 * square @ square) @ x
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Muon for matrices, and AdamW for all other weights."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.01):
        params = list(params)
        groups = [{"params": [p for p in params if p.ndim == 2], "matrix": True},
                  {"params": [p for p in params if p.ndim != 2], "matrix": False}]
        super().__init__(groups, {"lr": lr, "weight_decay": weight_decay})

    def matrix_step(self, p: torch.Tensor, notes: dict) -> torch.Tensor:
        """The direction for a matrix."""
        speed = notes.setdefault("speed", torch.zeros_like(p))
        speed.mul_(0.95).add_(p.grad)
        return even_out(p.grad + 0.95 * speed) * 0.2 * max(p.shape) ** 0.5

    def other_step(self, p: torch.Tensor, notes: dict) -> torch.Tensor:
        """The direction for any other weight, as in AdamW."""
        if not notes:
            notes |= {"steps": torch.tensor(0.0)}
            notes |= {"speed": torch.zeros_like(p), "size": torch.zeros_like(p)}
        notes["steps"] += 1
        notes["speed"].lerp_(p.grad, 0.1)
        notes["size"].lerp_(p.grad**2, 0.001)
        n = notes["steps"].item()
        size = (notes["size"] / (1 - 0.999**n)).sqrt()
        return notes["speed"] / (1 - 0.9**n) / (size + 1e-8)

    @torch.no_grad()
    def step(self) -> None:
        """Move every weight that has a gradient."""
        for group in self.param_groups:
            direction = self.matrix_step if group["matrix"] else self.other_step
            for p in group["params"]:
                if p.grad is not None:
                    way = direction(p, self.state[p])
                    p.mul_(1 - group["lr"] * group["weight_decay"]).sub_(way, alpha=group["lr"])
