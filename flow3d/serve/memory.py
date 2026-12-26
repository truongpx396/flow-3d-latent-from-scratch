# GENERATED from chapters/ch22_serving/main.py: edit the chapter, not this file.
"""Library code from chapters/ch22_serving. Its page explains every line."""

from contextlib import contextmanager, nullcontext

import torch


def weight_bytes(model: torch.nn.Module) -> int:
    """How much memory the weights of a network need."""
    return sum(w.numel() * w.element_size() for w in model.parameters())


@contextmanager
def visit(model: torch.nn.Module, device):
    """Load a network for a moment. Afterward it waits in the normal memory again."""
    model.to(device)
    try:
        yield model
    finally:
        model.to("cpu")
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()  # give the space back to the graphics card


def park(run) -> None:
    """Move both networks of a run out of the memory of the graphics card."""
    for model in (run.generator, run.autoencoder):
        with visit(model, "cpu"):
            pass


def make_shapes(run, seed: int, condition=None, count: int = 1, small: bool = False):
    """New shapes. With `small`, call `park` once before, and each network visits in turn."""
    load = visit if small else (lambda model, device: nullcontext())
    with load(run.generator, run.device):
        latent = run.new_latent(seed, count, condition)
    with load(run.autoencoder, run.device):
        return run.unpack(latent)
