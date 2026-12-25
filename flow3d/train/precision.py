# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter, not this file.
"""Library code from chapters/ch08_efficiency. Its page explains every line."""

import types
import weakref
from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint


def lower_precision(device, name: str):
    """Use it as: with lower_precision("cuda", "bf16"): ... Weights keep their precision."""
    if name == "fp32":
        return nullcontext()
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16)


def blocks_of(model: torch.nn.Module) -> list[torch.nn.Module]:
    """All blocks of all transformers inside a model."""
    lists = [m for name, m in model.named_modules() if name.split(".")[-1] == "blocks"]
    return [block for group in lists for block in group]


def _forget(block, *inputs):
    """Run a block without keeping its results. The backward pass runs it again."""
    if not torch.is_grad_enabled():
        return type(block).forward(block, *inputs)
    return checkpoint(types.MethodType(type(block).forward, block), *inputs, use_reentrant=False)


def checkpoint_blocks(model: torch.nn.Module) -> torch.nn.Module:
    """Switch on gradient checkpointing for every block."""
    for block in blocks_of(model):
        block.forward = types.MethodType(_forget, block)
    return model


def compile_problem() -> str:
    """Why this computer cannot compile networks, or an empty text when it can."""
    try:
        double = torch.compile(lambda x: (x * 2).cos())
        double(torch.ones(4))
    except Exception as problem:  # every system fails in its own way
        return f"this computer cannot compile: {type(problem).__name__}"
    return ""


def compile_blocks(model: torch.nn.Module) -> torch.nn.Module:
    """Compile every block in place. The names of the weights stay the same."""
    for block in blocks_of(model):
        block.compile()
    return model


def with_speed(loss, speed):
    """Wrap loss(model, step) with the speed-ups that a settings file asks for."""
    ready = weakref.WeakSet()

    def faster(model: torch.nn.Module, step: int) -> torch.Tensor:
        """The same loss, faster or with less memory."""
        if model not in ready:
            ready.add(model)
            if speed.grad_checkpointing:
                checkpoint_blocks(model)
            if speed.compile:
                compile_blocks(model)
        with lower_precision(next(model.parameters()).device, speed.precision):
            return loss(model, step)

    return faster
