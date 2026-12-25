# GENERATED from chapters/ch04_flow_matching/main.py: edit the chapter, not this file.
"""Library code from chapters/ch04_flow_matching. Its page explains every line."""

import torch


def drop_labels(label: torch.Tensor, nothing: int, rate: float = 0.1) -> torch.Tensor:
    """Replace a random share of the labels by the "no label" value."""
    hide = torch.rand(label.shape, device=label.device) < rate
    return torch.where(hide, torch.full_like(label, nothing), label)


def guided(model, nothing: int, strength: float):
    """Wrap a model so that it follows its label more strongly. Costs two looks per step."""
    if strength == 1.0:
        return model  # the normal arrow needs only one look

    def velocity(x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """The arrow without the label, plus `strength` times what the label adds."""
        both = torch.cat([label, torch.full_like(label, nothing)])
        with_label, without = model(torch.cat([x, x]), torch.cat([t, t]), both).chunk(2)
        return without + strength * (with_label - without)

    return velocity
