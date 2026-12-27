# GENERATED from chapters/ch20_scaling/main.py: edit the chapter, not this file.
"""Library code from chapters/ch20_scaling. Its page explains every line."""

import os
import pickle
import sys
import tempfile
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def team() -> tuple[int, int]:
    """My number, starting at 0, and how many workers there are."""
    if not (dist.is_available() and dist.is_initialized()):
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def wait_for_all() -> None:
    """Go on only when every worker is here."""
    if team()[1] > 1:
        dist.barrier()


def anybody(*questions: bool, device="cpu") -> list[bool]:
    """For each question: does at least one worker say yes? So all of them do the same."""
    if team()[1] == 1:
        return list(questions)
    answers = torch.tensor([float(q) for q in questions], device=device)
    dist.all_reduce(answers, op=dist.ReduceOp.MAX)
    return [a > 0 for a in answers.tolist()]


def sum_gradients(model: torch.nn.Module, loss: float = 0.0) -> float:
    """Replace the gradients by their sum over all workers. Returns the sum of the losses."""
    if team()[1] == 1:
        return loss
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    row = torch.cat([g.flatten() for g in grads] + [grads[0].new_tensor([loss])])
    dist.all_reduce(row)
    for g, new in zip(grads, row[:-1].split([g.numel() for g in grads]), strict=True):
        g.copy_(new.view_as(g))
    return row[-1].item()


@contextmanager
def first_worker_first():
    """The first worker does something, such as writing a file. Then the others follow."""
    if team()[0] > 0:
        wait_for_all()
    yield
    if team()[0] == 0:
        wait_for_all()


def _worker(rank: int, count: int, device: str, folder: str, work, args: tuple) -> None:
    """The life of one worker: join the team, work, and leave."""
    if device == "cuda":
        torch.cuda.set_device(rank)  # from now on, "cuda" means my own card
    else:
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 1) // count)))
        if sys.platform != "win32":  # talk inside this computer only
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    meeting = (Path(folder) / "meeting").as_uri()
    backend = "nccl" if device == "cuda" else "gloo"
    patience = timedelta(days=1)  # the first worker may prepare something for hours
    dist.init_process_group(
        backend, init_method=meeting, rank=rank, world_size=count, timeout=patience
    )
    try:
        answer = work(*args)
        if rank == 0:
            (Path(folder) / "answer").write_bytes(pickle.dumps(answer))
    finally:
        dist.destroy_process_group()


def run_team(work, count: int, device: str, *args):
    """Call work(*args) in several programs at once. Returns the answer of the first one."""
    if device == "cuda" and torch.cuda.device_count() < count:
        raise ValueError(f"this computer has {torch.cuda.device_count()} cards, not {count}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        torch.multiprocessing.spawn(_worker, (count, device, folder, work, args), nprocs=count)
        return pickle.loads((Path(folder) / "answer").read_bytes())


def practice(width: int, batch: int, steps: int, device: str = "cpu") -> tuple[float, torch.Tensor]:
    """Train a small model alone or in a team. Returns seconds per step and the weights."""
    import time

    from flow3d.nn.set_transformer import SetTransformer

    torch.set_num_threads(1)
    rank, count = team()
    torch.manual_seed(0)  # the same first weights and the same batches for everybody
    model = SetTransformer(8, width, 4, 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps + 1):
        x, goal = (torch.randn(batch, 64, 8, device=device) for _ in range(2))
        if step == 1:  # the first step is always slower, so the clock starts after it
            start = time.perf_counter()
        mine = slice(rank * batch // count, (rank + 1) * batch // count)
        t = torch.linspace(0, 1, batch, device=device)[mine]
        optimizer.zero_grad()
        loss = (model(x[mine], t) - goal[mine]).square().mean() * len(t) / batch
        loss.backward()
        sum_gradients(model)
        optimizer.step()
    weights = torch.cat([p.detach().flatten().cpu() for p in model.parameters()])
    return (time.perf_counter() - start) / steps, weights
