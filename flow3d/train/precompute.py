# GENERATED from chapters/ch08_efficiency/main.py: edit the chapter, not this file.
"""Library code from chapters/ch08_efficiency. Its page explains every line."""

import hashlib
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def fingerprint(model: torch.nn.Module, *data: torch.Tensor) -> str:
    """A short text that changes when any weight or any input changes."""
    mixed = hashlib.sha256()
    for x in [*model.state_dict().values(), *data]:
        mixed.update(str(tuple(x.shape)).encode())
        mixed.update(x.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
    return mixed.hexdigest()[:16]


def remember(path: Path, key: str, make) -> dict[str, torch.Tensor]:
    """Tensors from a file, if its fingerprint fits. Otherwise make them, and save them."""
    path = Path(path)
    if path.exists():
        with safe_open(str(path), framework="pt") as file:
            if (file.metadata() or {}).get("fingerprint") == key:
                return load_file(path)
    tensors = {name: x.contiguous() for name, x in make().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    save_file(tensors, partial, metadata={"fingerprint": key})
    os.replace(partial, path)  # so that a crash cannot leave half a file
    return tensors
