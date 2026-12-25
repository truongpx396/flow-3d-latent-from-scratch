"""Fixed seeds and the choice of device."""

import torch


def pick_device(name: str = "auto") -> torch.device:
    """Turn "auto", "cpu", "mps" or "cuda" into a device that this machine has."""
    has = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if name == "auto":
        name = next((n for n in ("cuda", "mps") if has[n]), "cpu")
    if name not in ("cpu", "mps", "cuda"):
        raise ValueError(f"unknown device {name!r}: choose auto, cpu, mps or cuda")
    if name != "cpu" and not has[name]:
        raise ValueError(f"this computer has no {name!r} device: use --device cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    """Make every random number that PyTorch draws repeatable."""
    torch.manual_seed(seed)


def seeded(*numbers: int) -> torch.Generator:
    """A private CPU random source. The same numbers always give the same source."""
    mixed = 0
    for n in numbers:
        mixed = (mixed * 1_000_003 + int(n) + 1) % (2**63 - 1)
    return torch.Generator().manual_seed(mixed)
