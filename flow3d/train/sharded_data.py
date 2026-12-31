# GENERATED from chapters/ch20_scaling/main.py: edit the chapter, not this file.
"""Library code from chapters/ch20_scaling. Its page explains every line."""

from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from flow3d.core.device import seeded


def write_shards(folder: Path, tensors: dict[str, torch.Tensor], per_shard: int) -> list[Path]:
    """Pack objects into files of nearly equal size. Row i of every tensor belongs to object i."""
    folder.mkdir(parents=True, exist_ok=True)
    count = len(next(iter(tensors.values())))
    parts = torch.arange(count).tensor_split(max(1, count // per_shard))
    paths = [folder / f"shard-{i:05d}.safetensors" for i in range(len(parts))]
    for path, rows in zip(paths, parts, strict=True):
        save_file({k: v[rows].contiguous() for k, v in tensors.items()}, path)
    return paths


class Shards:
    """Reads shards for one worker, in an order that depends only on the seed and the epoch."""

    def __init__(self, folder: Path, seed: int = 0, worker: int = 0, workers: int = 1):
        self.paths = sorted(Path(folder).glob("shard-*.safetensors"))
        if len(self.paths) < workers:
            raise ValueError(f"{len(self.paths)} shards are not enough for {workers} workers")
        self.seed, self.worker, self.workers = seed, worker, workers
        self.smallest = min(self._rows(p) for p in self.paths)

    @staticmethod
    def _rows(path: Path) -> int:
        """How many objects a shard holds. This reads only the start of the file."""
        with safe_open(str(path), framework="pt") as f:
            return f.get_slice(next(iter(f.keys()))).get_shape()[0]

    def batches(self, epoch: int, size: int, skip: int = 0) -> Iterator[dict[str, torch.Tensor]]:
        """All batches of one epoch. skip: how many were used before the run was stopped."""
        if size > self.smallest:
            raise ValueError(f"a batch of {size} does not fit into a shard of {self.smallest}")
        order = torch.randperm(len(self.paths), generator=seeded(self.seed, epoch)).tolist()
        even = len(order) // self.workers * self.workers  # everybody gets equally many shards
        each = self.smallest // size  # and equally many batches from each shard
        for number, i in enumerate(order[self.worker : even : self.workers]):
            if skip >= (number + 1) * each:
                continue  # used before, so do not even open it
            shard = load_file(self.paths[i])
            rows = torch.randperm(len(next(iter(shard.values()))), generator=seeded(epoch, i))
            for k in range(max(0, skip - number * each), each):
                picked = rows[k * size : (k + 1) * size]
                yield {name: values[picked] for name, values in shard.items()}
