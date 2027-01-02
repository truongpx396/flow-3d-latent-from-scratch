# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter, not this file.
"""Library code from chapters/ch08_efficiency. Its page explains every line."""

import time
from collections import defaultdict
from contextlib import contextmanager

import torch


def wait(device: torch.device | str = "cpu") -> None:
    """Wait until the graphics card has finished. It works on its own while Python goes on."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def seconds(step, tries: int = 5, device="cpu") -> float:
    """The fastest of several tries. Other programs can only make a step slower, never faster."""
    fastest = float("inf")
    for _ in range(tries + 1):  # one more, because the first call is always slow
        wait(device)
        start = time.perf_counter()
        step()
        wait(device)
        fastest = min(fastest, time.perf_counter() - start)
    return fastest


def kept_bytes(model: torch.nn.Module, forward) -> int:
    """How many bytes a forward pass keeps for the backward pass, without the weights."""
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    kept = {}

    def note(x: torch.Tensor) -> torch.Tensor:
        """Remember the place and size of a stored tensor. A shared place counts once."""
        place = x.untyped_storage().data_ptr()
        if place not in weights:
            kept[place] = x.untyped_storage().nbytes()
        return x.detach()  # without this, the memory is never free again

    with torch.autograd.graph.saved_tensors_hooks(note, lambda x: x):
        result = forward()  # holding the result keeps every place in use
    del result
    return sum(kept.values())


class Parts:
    """A stopwatch for the named parts of a step."""

    def __init__(self, device="cpu"):
        self.device, self.spent = device, defaultdict(float)

    @contextmanager
    def __call__(self, name: str):
        """Use it as: with parts("encode"): ..."""
        wait(self.device)
        start = time.perf_counter()
        yield
        wait(self.device)
        self.spent[name] += time.perf_counter() - start

    def share(self, name: str) -> float:
        """The part of the total time, from 0 to 1."""
        return self.spent[name] / sum(self.spent.values())

    def slowest(self) -> str:
        """Where to look first."""
        return max(self.spent, key=self.spent.get)

    def show(self) -> None:
        """The parts, slowest first."""
        for name in sorted(self.spent, key=self.spent.get, reverse=True):
            print(f"{name:16} {self.spent[name]:7.3f} s {self.share(name):6.0%}")
